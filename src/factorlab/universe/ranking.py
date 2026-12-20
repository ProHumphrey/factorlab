"""Investable universe on a date: top N companies by market cap after a liquidity screen.

One row per company (CIK). Where a company has several listed share classes
(GOOGL/GOOG), the most liquid one is the trading line; market cap uses the
company's total share count at that line's price.

Survivorship caveat: SEC's ticker map lists today's tickers only, so this universe
misses companies that were later delisted or renamed. Good enough for live/paper
trading; the historical backtest must use CRSP (see docs/research_plan.md).
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from .marketcap import market_cap, shares_for_market_cap

UNIVERSE_COLUMNS = [
    "cik", "ticker", "name", "exchange", "market_cap", "median_dollar_volume",
    "close", "price_date", "shares", "shares_end", "shares_tag",
]


def median_dollar_volume(
    prices: pd.DataFrame, as_of: pd.Timestamp, window: int = 60, min_fraction: float = 0.8
) -> float | None:
    """Median raw close x volume over the last `window` trading days up to as_of."""
    recent = prices.loc[:as_of].tail(window)
    if len(recent) < window * min_fraction:
        return None
    return float((recent["close"] * recent["volume"]).median())


def rank_universe(
    tickers: pd.DataFrame,
    load_facts: Callable[[int], pd.DataFrame | None],
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    top_n: int = 1000,
    min_median_dollar_volume: float = 10e6,
    adv_window: int = 60,
    filing_lag_days: int = 1,
) -> pd.DataFrame:
    """Rank companies by point-in-time market cap.

    tickers: SEC map with cik, ticker, name, exchange.
    load_facts: CIK -> company facts frame (None if not downloaded).
    prices: ticker -> price frame indexed by date.
    filing_lag_days: only use filings made at least this many days before as_of.
    """
    as_of = pd.Timestamp(as_of)
    facts_as_of = as_of - pd.Timedelta(days=filing_lag_days)
    rows = []
    for cik, listings in tickers[tickers["ticker"].isin(prices.keys())].groupby("cik"):
        # most liquid share class is the trading line
        liquidity = {
            t: median_dollar_volume(prices[t], as_of, adv_window) for t in listings["ticker"]
        }
        liquidity = {t: v for t, v in liquidity.items() if v is not None}
        if not liquidity:
            continue
        ticker = max(liquidity, key=liquidity.get)
        if liquidity[ticker] < min_median_dollar_volume:
            continue

        facts = load_facts(int(cik))
        if facts is None or facts.empty:
            continue
        shares = shares_for_market_cap(facts, facts_as_of)
        if shares is None:
            continue
        mc = market_cap(prices[ticker], shares, as_of)
        if mc is None:
            continue

        listing = listings[listings["ticker"] == ticker].iloc[0]
        rows.append(
            {
                "cik": int(cik),
                "ticker": ticker,
                "name": listing["name"],
                "exchange": listing["exchange"],
                "market_cap": mc[0],
                "median_dollar_volume": liquidity[ticker],
                "close": float(prices[ticker].loc[mc[1], "close"]),
                "price_date": mc[1],
                "shares": shares.value,
                "shares_end": shares.period_end,
                "shares_tag": shares.tag,
            }
        )

    df = pd.DataFrame(rows, columns=UNIVERSE_COLUMNS)
    df = df.sort_values("market_cap", ascending=False).head(top_n).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.insert(1, "as_of", as_of)
    return df
