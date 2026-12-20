"""Factor engine: raw signals -> sector-neutral scores -> one composite.

For each signal, companies are ranked within their FF12 sector and the ranks are
mapped to normal scores, z = Phi^-1((rank - 0.5) / n). That is robust to outliers
by construction (no winsorising needed beyond the final clip at +/-3) and puts every
signal on the same scale. Sectors with fewer than `min_sector_size` scored names
are pooled together so tiny groups don't produce extreme scores.

The composite is the weighted mean of the available scores, with weights
renormalised over what's available; a company needs at least `min_signals`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

from ..fundamentals import field_value
from .sectors import ff12
from .signals import (
    cash_return_on_capital,
    downside_deviation,
    earnings_event_date,
    earnings_yield,
    event_abnormal_return,
    momentum_12_1,
)

SIGNALS = ("value", "cash_quality", "surprise", "low_downside", "momentum")
# Fixed a priori in docs/research_plan.md section 4. Do not tune on backtest results.
DEFAULT_WEIGHTS = {
    "value": 0.20,
    "cash_quality": 0.20,
    "surprise": 0.15,
    "low_downside": 0.15,
    "momentum": 0.30,
}
# Cash flow and capital mean something different for banks and insurers.
EXCLUDE = {"cash_quality": {"Money"}}

_PHI_INV = NormalDist().inv_cdf


@dataclass(frozen=True)
class EngineConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    min_signals: int = 3
    min_sector_size: int = 5
    filing_lag_days: int = 1
    clip: float = 3.0


def normal_scores(values: pd.Series) -> pd.Series:
    """Rank -> normal score within the given values; NaN stays NaN."""
    valid = values.dropna()
    n = len(valid)
    if n == 0:
        return pd.Series(np.nan, index=values.index)
    if n == 1:
        return pd.Series(0.0, index=valid.index).reindex(values.index)
    ranks = valid.rank(method="average")
    z = ranks.map(lambda r: _PHI_INV((r - 0.5) / n))
    return z.reindex(values.index)


def sector_neutral_scores(
    raw: pd.Series, sectors: pd.Series, min_sector_size: int = 5, clip: float = 3.0
) -> pd.Series:
    counts = raw.notna().groupby(sectors.fillna("Other")).transform("sum")
    group = sectors.fillna("Other").where(counts >= min_sector_size, "_pooled")
    z = raw.groupby(group, group_keys=False).apply(normal_scores)
    return z.reindex(raw.index).clip(-clip, clip)


def market_index(prices: dict[str, pd.DataFrame], tickers: list[str]) -> pd.Series:
    """Equal-weighted total-return index of the given tickers (market proxy)."""
    rets = pd.DataFrame(
        {t: prices[t]["close_adj"].pct_change() for t in tickers if t in prices}
    )
    daily = rets.mean(axis=1, skipna=True).fillna(0.0)
    return (1.0 + daily).cumprod()


def raw_signals(
    universe: pd.DataFrame,
    load_facts: Callable[[int], pd.DataFrame | None],
    load_filings: Callable[[int], pd.DataFrame | None],
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    filing_lag_days: int = 1,
) -> pd.DataFrame:
    """One row per universe company: sector + the five raw signals."""
    as_of = pd.Timestamp(as_of)
    facts_as_of = as_of - pd.Timedelta(days=filing_lag_days)
    tickers = universe["ticker"].tolist()
    market = market_index(prices, tickers)
    trading_days = market.index

    rows = []
    for u in universe.itertuples(index=False):
        facts = load_facts(u.cik)
        filings = load_filings(u.cik)
        px = prices[u.ticker]["close_adj"] if u.ticker in prices else pd.Series(dtype=float)

        def fv(name: str) -> float | None:
            if facts is None:
                return None
            v = field_value(facts, name, facts_as_of)
            return v.value if v else None

        sic = None
        if filings is not None and not filings.empty and pd.notna(filings["sic"].iloc[0]):
            sic = int(filings["sic"].iloc[0])

        event = earnings_event_date(filings, facts_as_of, trading_days)
        rows.append(
            {
                "cik": u.cik,
                "ticker": u.ticker,
                "sic": sic,
                "sector": ff12(sic),
                "market_cap": u.market_cap,
                "value": earnings_yield(fv("net_income"), u.market_cap),
                "cash_quality": cash_return_on_capital(
                    fv("operating_cash_flow"), fv("capex"),
                    fv("total_assets"), fv("current_liabilities"),
                ),
                "earnings_event": event,
                "surprise": (
                    event_abnormal_return(px, market, event, as_of) if event is not None else None
                ),
                "downside_dev": downside_deviation(px, as_of),
                "momentum": momentum_12_1(px, as_of),
            }
        )
    df = pd.DataFrame(rows)
    df["low_downside"] = -df["downside_dev"]
    for col in SIGNALS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def score(raw: pd.DataFrame, config: EngineConfig = EngineConfig()) -> pd.DataFrame:
    """Add z_<signal> columns, the composite, and its rank."""
    df = raw.copy()
    for sig in SIGNALS:
        values = df[sig].copy()
        if sig in EXCLUDE:
            values[df["sector"].isin(EXCLUDE[sig])] = np.nan
        df[f"z_{sig}"] = sector_neutral_scores(
            values, df["sector"], config.min_sector_size, config.clip
        )

    z = df[[f"z_{s}" for s in SIGNALS]].to_numpy(dtype=float)
    w = np.array([config.weights.get(s, 0.0) for s in SIGNALS])
    available = ~np.isnan(z)
    weight_sum = (available * w).sum(axis=1)
    composite = np.where(available, z * w, 0.0).sum(axis=1) / np.where(weight_sum > 0, weight_sum, np.nan)
    df["n_signals"] = available.sum(axis=1)
    df["composite"] = np.where(df["n_signals"] >= config.min_signals, composite, np.nan)
    df["composite_rank"] = df["composite"].rank(ascending=False, method="first")
    return df.sort_values("composite_rank", na_position="last").reset_index(drop=True)


def compute_factors(
    universe: pd.DataFrame,
    load_facts: Callable[[int], pd.DataFrame | None],
    load_filings: Callable[[int], pd.DataFrame | None],
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    config: EngineConfig = EngineConfig(),
) -> pd.DataFrame:
    raw = raw_signals(universe, load_facts, load_filings, prices, as_of, config.filing_lag_days)
    out = score(raw, config)
    out.insert(0, "as_of", pd.Timestamp(as_of))
    return out
