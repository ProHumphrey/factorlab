"""Factor engine: raw signals -> sector-neutral scores -> one composite.

For each signal, companies are ranked within their FF12 sector and the ranks are
mapped to normal scores, z = Phi^-1((rank - 0.5) / n). That is robust to outliers
by construction (no winsorising needed beyond the final clip at +/-3) and puts every
signal on the same scale. Sectors with fewer than `min_sector_size` scored names
are pooled together so tiny groups don't produce extreme scores.

The composite is the weighted mean of the available scores, with weights
renormalised over what's available; a company needs at least `min_signals`.

Turnover variants (docs/research_plan.md section 5), off by default:
- E, `surprise_decay_days`: the surprise z-score fades linearly to zero with the
  age of the earnings event instead of switching off when the event goes stale.
- F, `smooth_months`: each z-score is averaged (over the values available) across
  this and the previous months' scores before the composite is formed; see
  `smooth_scores`, which the backtester calls with earlier months' frames.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from ..sources.base import DataSource, EventContext
from .sectors import ff12
from .signals import (
    cash_return_on_capital,
    downside_deviation,
    earnings_yield,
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
    surprise_decay_days: int | None = None  # variant E (100)
    smooth_months: int | None = None  # variant F (3)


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
    source: DataSource,
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    filing_lag_days: int = 1,
) -> pd.DataFrame:
    """One row per universe company: sector + the five raw signals."""
    as_of = pd.Timestamp(as_of)
    known_as_of = as_of - pd.Timedelta(days=filing_lag_days)
    tickers = universe["ticker"].tolist()
    market = market_index(prices, tickers)
    ctx = EventContext(prices, market, market.index, as_of, known_as_of)

    rows = []
    for u in universe.itertuples(index=False):
        company = getattr(u, source.key)
        px = prices[u.ticker]["close_adj"] if u.ticker in prices else pd.Series(dtype=float)

        def fv(name: str) -> float | None:
            return source.fundamental(company, name, known_as_of)

        sic = source.sic(company, as_of)
        event, surprise = source.surprise(company, u.ticker, ctx)
        rows.append(
            {
                source.key: company,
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
                "surprise": surprise,
                "downside_dev": downside_deviation(px, as_of),
                "momentum": momentum_12_1(px, as_of),
            }
        )
    df = pd.DataFrame(rows)
    df["low_downside"] = -df["downside_dev"]
    for col in SIGNALS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def score(
    raw: pd.DataFrame,
    config: EngineConfig = EngineConfig(),
    as_of: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Add z_<signal> columns, the composite, and its rank."""
    df = raw.copy()
    for sig in SIGNALS:
        values = df[sig].copy()
        if sig in EXCLUDE:
            values[df["sector"].isin(EXCLUDE[sig])] = np.nan
        df[f"z_{sig}"] = sector_neutral_scores(
            values, df["sector"], config.min_sector_size, config.clip
        )
    if config.surprise_decay_days:
        if as_of is None:
            raise ValueError("surprise_decay_days needs as_of")
        return decay_surprise(df, config, as_of)
    return combine(df, config)


def decay_surprise(df: pd.DataFrame, config: EngineConfig, as_of: pd.Timestamp | str) -> pd.DataFrame:
    """Variant E applied to undecayed scores: fade z_surprise, then re-rank."""
    known_as_of = pd.Timestamp(as_of) - pd.Timedelta(days=config.filing_lag_days)
    df = df.copy()
    df["z_surprise"] = df["z_surprise"] * surprise_decay(
        df["earnings_event"], known_as_of, config.surprise_decay_days
    )
    return combine(df, config)


def surprise_decay(events: pd.Series, known_as_of: pd.Timestamp, days: int) -> pd.Series:
    """Linear fade from 1 on the event day to 0 after `days`; no event date -> 1."""
    age = (known_as_of - pd.to_datetime(events)).dt.days
    return (1.0 - age / days).clip(0.0, 1.0).fillna(1.0)


def combine(df: pd.DataFrame, config: EngineConfig = EngineConfig()) -> pd.DataFrame:
    """Composite = weighted mean of the available z-scores; rank it."""
    df = df.copy()
    z = df[[f"z_{s}" for s in SIGNALS]].to_numpy(dtype=float)
    w = np.array([config.weights.get(s, 0.0) for s in SIGNALS])
    available = ~np.isnan(z)
    weight_sum = (available * w).sum(axis=1)
    composite = np.where(available, z * w, 0.0).sum(axis=1) / np.where(weight_sum > 0, weight_sum, np.nan)
    df["n_signals"] = available.sum(axis=1)
    df["composite"] = np.where(df["n_signals"] >= config.min_signals, composite, np.nan)
    df["composite_rank"] = df["composite"].rank(ascending=False, method="first")
    return df.sort_values("composite_rank", na_position="last").reset_index(drop=True)


def smooth_scores(
    current: pd.DataFrame, history: list[pd.DataFrame], config: EngineConfig = EngineConfig()
) -> pd.DataFrame:
    """Variant F: replace each z-score with its mean over `current` and the earlier
    frames in `history` (most recent first; only the first smooth_months - 1 are
    used), ignoring months where it was missing. Rows stay those of `current`."""
    keep = (config.smooth_months or 1) - 1
    if keep <= 0 or not history:
        return current
    cols = [f"z_{s}" for s in SIGNALS]
    idx = current["ticker"]
    stack = [current.set_index("ticker")[cols]]
    stack += [h.drop_duplicates("ticker").set_index("ticker")[cols].reindex(idx) for h in history[:keep]]
    with warnings.catch_warnings():  # all-NaN cells stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(np.stack([f.to_numpy(dtype=float) for f in stack]), axis=0)
    out = current.copy()
    out[cols] = mean
    return combine(out, config)


def compute_factors(
    universe: pd.DataFrame,
    source: DataSource,
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    config: EngineConfig = EngineConfig(),
) -> pd.DataFrame:
    raw = raw_signals(universe, source, prices, as_of, config.filing_lag_days)
    out = score(raw, config, as_of)
    out.insert(0, "as_of", pd.Timestamp(as_of))
    return out
