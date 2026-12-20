"""Raw signal values for one company on one date. Higher = better for every signal.

Definitions are fixed in docs/research_plan.md section 4; change them there first.
All price-based signals use `close_adj` (split + dividend adjusted total return).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16


# --- fundamentals ----------------------------------------------------------

def earnings_yield(net_income_ttm: float | None, market_cap: float | None) -> float | None:
    """Value: TTM net income / market cap. Negative earnings rank low, not excluded."""
    if net_income_ttm is None or not market_cap or market_cap <= 0:
        return None
    return net_income_ttm / market_cap


def cash_return_on_capital(
    operating_cash_flow: float | None,
    capex: float | None,
    total_assets: float | None,
    current_liabilities: float | None,
) -> float | None:
    """Cash quality (CROCI proxy): free cash flow / capital employed."""
    if None in (operating_cash_flow, total_assets, current_liabilities):
        return None
    capital = total_assets - current_liabilities
    if capital <= 0:
        return None
    return (operating_cash_flow - (capex or 0.0)) / capital


# --- prices ------------------------------------------------------------------

def momentum_12_1(
    close_adj: pd.Series, as_of: pd.Timestamp, lookback: int = 252, skip: int = 21
) -> float | None:
    """Total return from ~12 months ago to ~1 month ago (skips short-term reversal)."""
    px = close_adj.loc[:as_of].dropna()
    if len(px) < lookback + 1:
        return None
    start, end = px.iloc[-(lookback + 1)], px.iloc[-(skip + 1)]
    if start <= 0:
        return None
    return end / start - 1.0


def downside_deviation(
    close_adj: pd.Series,
    as_of: pd.Timestamp,
    months: int = 36,
    min_months: int = 24,
    target: float = 0.0,
) -> float | None:
    """Annualised downside deviation of monthly returns below `target` (Sortino's
    denominator). Returned as-is; the engine negates it so lower risk scores higher."""
    px = close_adj.loc[:as_of].dropna()
    if px.empty:
        return None
    monthly = px.resample("ME").last()
    # drop an in-progress month so every return covers a full month
    if monthly.index[-1] > as_of:
        monthly = monthly.iloc[:-1]
    rets = monthly.pct_change().dropna().tail(months)
    if len(rets) < min_months:
        return None
    shortfall = np.minimum(rets.to_numpy() - target, 0.0)
    return float(math.sqrt(np.mean(shortfall**2)) * math.sqrt(12))


# --- earnings surprise (live proxy) -----------------------------------------

def earnings_event_date(
    filings: pd.DataFrame | None,
    as_of: pd.Timestamp,
    trading_days: pd.DatetimeIndex,
    max_age_days: int = 100,
) -> pd.Timestamp | None:
    """First trading day the market could react to the latest earnings release.

    Uses 8-K Item 2.02 (earnings press release); falls back to the latest 10-Q/10-K.
    A release accepted at/after 16:00 ET moves the reaction to the next trading day.
    """
    if filings is None or filings.empty:
        return None
    f = filings[filings["filing_date"] <= as_of]
    earnings = f[f["form"].str.startswith("8-K") & f["items"].str.contains("2.02", regex=False)]
    if earnings.empty:
        earnings = f[f["form"].str.match(r"^10-[QK]")]
    if earnings.empty:
        return None
    latest = earnings.sort_values(["filing_date", "acceptance"]).iloc[-1]
    if (as_of - latest["filing_date"]).days > max_age_days:
        return None

    day = latest["filing_date"]
    acc = latest["acceptance"]
    if pd.notna(acc) and acc.tz_convert(MARKET_TZ).hour >= MARKET_CLOSE_HOUR:
        day = day + pd.Timedelta(days=1)
    pos = trading_days.searchsorted(day)  # first trading day on/after `day`
    if pos >= len(trading_days) or trading_days[pos] > as_of:
        return None
    return trading_days[pos]


def event_abnormal_return(
    close_adj: pd.Series,
    market_close: pd.Series,
    event_day: pd.Timestamp,
    as_of: pd.Timestamp,
) -> float | None:
    """Stock minus market return from the close before the event day to the close
    the day after it (a 2-day window). None if the window isn't complete by as_of."""
    px = close_adj.dropna()
    pos = px.index.searchsorted(event_day)
    if pos == 0 or pos + 1 >= len(px) or px.index[pos] != event_day:
        return None
    before, after = px.index[pos - 1], px.index[pos + 1]
    if after > as_of or before not in market_close.index or after not in market_close.index:
        return None
    stock = px.loc[after] / px.loc[before] - 1.0
    market = market_close.loc[after] / market_close.loc[before] - 1.0
    return float(stock - market)
