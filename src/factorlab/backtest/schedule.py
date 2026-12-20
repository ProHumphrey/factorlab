"""Rebalance calendar.

Signals are computed at the close of the last trading day of a period (the signal
date) and executed at the close of the next trading day, so no trade uses
information it couldn't have had.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

Frequency = Literal["monthly", "annual"]


def signal_dates(
    trading_days: pd.DatetimeIndex,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    frequency: Frequency = "monthly",
    annual_month: int = 12,
) -> pd.DatetimeIndex:
    """Last trading day of each month (or of `annual_month` each year) in [start, end]."""
    days = trading_days[(trading_days >= pd.Timestamp(start)) & (trading_days <= pd.Timestamp(end))]
    s = pd.Series(days, index=days)
    last = s.groupby([days.year, days.month]).max()
    out = pd.DatetimeIndex(last.values)
    if frequency == "annual":
        out = out[out.month == annual_month]
    # drop a final month that hasn't finished yet (data ends mid-month)
    if len(out) and out[-1] == trading_days[-1]:
        if (trading_days[-1] + pd.offsets.BDay(1)).month == trading_days[-1].month:
            out = out[:-1]
    return out


def execution_date(trading_days: pd.DatetimeIndex, signal_date: pd.Timestamp, lag: int = 1) -> pd.Timestamp | None:
    pos = trading_days.searchsorted(signal_date)
    if pos + lag >= len(trading_days):
        return None
    return trading_days[pos + lag]
