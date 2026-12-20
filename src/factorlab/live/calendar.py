"""Which signal date applies today, and when it trades. Pure functions over a
list of trading days (from Alpaca's market calendar)."""

from __future__ import annotations

import pandas as pd


def is_month_end_trading_day(day: pd.Timestamp, trading_days: pd.DatetimeIndex) -> bool:
    day = pd.Timestamp(day).normalize()
    if day not in trading_days:
        return False
    pos = trading_days.get_loc(day)
    return pos + 1 >= len(trading_days) or trading_days[pos + 1].month != day.month


def latest_signal_date(as_of: pd.Timestamp, trading_days: pd.DatetimeIndex) -> pd.Timestamp:
    """Most recent month-end trading day on or before as_of."""
    as_of = pd.Timestamp(as_of).normalize()
    days = trading_days[trading_days <= as_of]
    for day in reversed(days):
        if is_month_end_trading_day(day, trading_days):
            return day
    raise ValueError(f"no month-end trading day on or before {as_of:%Y-%m-%d}")


def next_trading_day(day: pd.Timestamp, trading_days: pd.DatetimeIndex) -> pd.Timestamp:
    pos = trading_days.searchsorted(pd.Timestamp(day).normalize(), side="right")
    if pos >= len(trading_days):
        raise ValueError("calendar too short")
    return trading_days[pos]


def trading_days_late(signal: pd.Timestamp, today: pd.Timestamp, trading_days: pd.DatetimeIndex) -> int:
    """Trading days between the planned execution day (signal + 1 trading day) and
    today: 0 on time, positive if late, negative if too early."""
    planned = next_trading_day(signal, trading_days)
    today = pd.Timestamp(today).normalize()
    pos_today = int(trading_days.searchsorted(today, side="right")) - 1
    return pos_today - int(trading_days.get_loc(planned))
