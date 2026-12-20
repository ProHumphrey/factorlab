"""Download daily bars from Alpaca's market data API.

Three versions of each bar are fetched and merged:
- raw:   prices as traded that day. Used with raw volume for dollar volume,
         and with shares outstanding for market cap.
- split: split-adjusted only. raw / split gives the cumulative split factor, which
         converts a reported share count to the share units of a later date.
- all:   split + dividend adjusted (total return). Used for returns and momentum.

The SIP feed (all US exchanges) is needed for realistic volumes; Alpaca's free plan
allows historical SIP bars except for the most recent 15 minutes. IEX alone is a
small slice of volume and would break the liquidity screen.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from ..config import Settings, get_settings

PRICE_COLUMNS = [
    "ticker", "date", "open", "high", "low", "close", "volume", "vwap",
    "close_split", "close_adj",
]
MARKET_TZ = "America/New_York"


def to_alpaca_symbol(ticker: str) -> str:
    """SEC uses BRK-B, Alpaca uses BRK.B."""
    return ticker.upper().replace("-", ".")


def from_alpaca_symbol(symbol: str) -> str:
    return symbol.upper().replace(".", "-")


def make_data_client(settings: Settings | None = None) -> StockHistoricalDataClient:
    s = settings or get_settings()
    if not (s.alpaca_api_key and s.alpaca_secret_key):
        raise ValueError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (paper keys work).")
    return StockHistoricalDataClient(s.alpaca_api_key, s.alpaca_secret_key)


def bars_to_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """Alpaca BarSet.df (MultiIndex symbol, timestamp) -> flat frame keyed by ticker/date."""
    if bars.empty:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume", "vwap"])
    df = bars.reset_index()
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
    df["date"] = ts.dt.tz_localize(None).dt.normalize()
    df["ticker"] = df["symbol"].map(from_alpaca_symbol)
    if "vwap" not in df.columns:
        df["vwap"] = float("nan")
    return df[["ticker", "date", "open", "high", "low", "close", "volume", "vwap"]]


def _fetch(
    client: StockHistoricalDataClient,
    symbols: list[str],
    start: datetime,
    end: datetime,
    adjustment: Adjustment,
    feed: DataFeed,
) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=adjustment,
        feed=feed,
    )
    return bars_to_frame(client.get_stock_bars(request).df)


def merge_adjustments(raw: pd.DataFrame, split: pd.DataFrame, adj: pd.DataFrame) -> pd.DataFrame:
    keys = ["ticker", "date"]
    out = raw.merge(
        split[keys + ["close"]].rename(columns={"close": "close_split"}), on=keys, how="left"
    ).merge(adj[keys + ["close"]].rename(columns={"close": "close_adj"}), on=keys, how="left")
    return out[PRICE_COLUMNS].sort_values(keys).reset_index(drop=True)


def fetch_daily_prices(
    client: StockHistoricalDataClient,
    tickers: Iterable[str],
    start: str | datetime,
    end: str | datetime | None = None,
    feed: DataFeed = DataFeed.SIP,
    batch_size: int = 200,
) -> Iterable[pd.DataFrame]:
    """Yield merged price frames, one per batch of tickers."""
    start = pd.Timestamp(start).to_pydatetime()
    # stay clear of the free plan's 15-minute SIP restriction
    end = pd.Timestamp(end).to_pydatetime() if end else (
        pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    ).to_pydatetime()
    tickers = sorted({t.upper() for t in tickers})
    for i in range(0, len(tickers), batch_size):
        symbols = [to_alpaca_symbol(t) for t in tickers[i : i + batch_size]]
        raw = _fetch(client, symbols, start, end, Adjustment.RAW, feed)
        if raw.empty:
            continue
        split = _fetch(client, symbols, start, end, Adjustment.SPLIT, feed)
        adj = _fetch(client, symbols, start, end, Adjustment.ALL, feed)
        yield merge_adjustments(raw, split, adj)
