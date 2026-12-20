"""Standardised unexpected earnings (SUE) from I/B/E/S, point in time.

SUE = (actual EPS - consensus EPS) / share price, where (docs/research_plan.md §4):
- actual: I/B/E/S unadjusted actual quarterly EPS;
- consensus: median forecast for that quarter from the last I/B/E/S summary
  before the announcement (at most 90 days old), restated to the announcement's
  share basis with CRSP's split factor if a split happened in between;
- price: CRSP close on the last trading day before the announcement.

An announcement counts as known from its date, or the next day if it came at or
after 16:00 ET (or at an unknown time). Like the live proxy, the latest known
announcement is used, and one older than 100 days counts as missing.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

MARKET_CLOSE_SECONDS = 16 * 3600
MAX_CONSENSUS_AGE_DAYS = 90
MAX_EVENT_AGE_DAYS = 100
MAX_LINK_SCORE = 2   # WRDS link quality: 1 best ... 6 worst


def seconds_of_day(t) -> float | None:
    """I/B/E/S announcement time (time, 'HH:MM:SS', or seconds) -> seconds after midnight."""
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return None
    if isinstance(t, dt.time):
        return t.hour * 3600 + t.minute * 60 + t.second
    if isinstance(t, str):
        parts = t.strip().split(":")
        if len(parts) < 2:
            return None
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + (int(parts[2]) if len(parts) > 2 else 0)
    if isinstance(t, pd.Timedelta):
        return t.total_seconds()
    return float(t)


def available_date(anndats: pd.Timestamp, anntims) -> pd.Timestamp:
    secs = seconds_of_day(anntims)
    after_close = secs is None or secs >= MARKET_CLOSE_SECONDS
    return anndats + pd.Timedelta(days=1) if after_close else anndats


class IbesSurprise:
    def __init__(self, actuals: pd.DataFrame, consensus: pd.DataFrame, link: pd.DataFrame):
        act = actuals.dropna(subset=["anndats", "value", "pends"]).copy()
        act = act.sort_values("anndats").drop_duplicates(["ticker", "pends"], keep="first")
        self._actuals = {t: d for t, d in act.groupby("ticker")}
        cons = consensus.dropna(subset=["medest", "statpers", "fpedats"]).sort_values("statpers")
        self._consensus = {t: d for t, d in cons.groupby("ticker")}
        lk = link[link["score"] <= MAX_LINK_SCORE].dropna(subset=["permno"]).copy()
        lk["permno"] = lk["permno"].astype("int64")
        lk["sdate"] = pd.to_datetime(lk["sdate"])
        lk["edate"] = pd.to_datetime(lk["edate"])
        self._links = {p: d.sort_values("score") for p, d in lk.groupby("permno")}
        self._cache: dict[int, pd.DataFrame] = {}

    def events(self, permno: int, prices: pd.DataFrame | None) -> pd.DataFrame:
        """All of a stock's announcements with SUE: anndats, available, event_day, sue."""
        permno = int(permno)
        if permno in self._cache:
            return self._cache[permno]
        rows = []
        links = self._links.get(permno)
        if links is not None and prices is not None and not prices.empty:
            px = prices[["close", "close_split"]].dropna()
            factor = px["close"] / px["close_split"]   # CRSP cfacpr
            for lk in links.itertuples(index=False):
                act = self._actuals.get(lk.ticker)
                if act is None:
                    continue
                if pd.notna(lk.sdate):
                    act = act[act["anndats"] >= lk.sdate]
                if pd.notna(lk.edate):
                    act = act[act["anndats"] <= lk.edate]
                for a in act.itertuples(index=False):
                    sue = self._sue(a, self._consensus.get(lk.ticker), px, factor)
                    if sue is None:
                        continue
                    avail = available_date(a.anndats, a.anntims)
                    pos = px.index.searchsorted(avail)
                    rows.append({
                        "anndats": a.anndats, "available": avail,
                        "event_day": px.index[pos] if pos < len(px) else pd.NaT, "sue": sue,
                    })
        out = pd.DataFrame(rows, columns=["anndats", "available", "event_day", "sue"])
        out = out.sort_values("anndats").drop_duplicates("anndats", keep="first").reset_index(drop=True)
        self._cache[permno] = out
        return out

    @staticmethod
    def _sue(a, cons: pd.DataFrame | None, px: pd.DataFrame, factor: pd.Series) -> float | None:
        if cons is None:
            return None
        c = cons[(cons["fpedats"] == a.pends) & (cons["statpers"] < a.anndats)
                 & (cons["statpers"] >= a.anndats - pd.Timedelta(days=MAX_CONSENSUS_AGE_DAYS))]
        if c.empty:
            return None
        c = c.iloc[-1]
        before = px.loc[: a.anndats - pd.Timedelta(days=1)]
        at_stat = factor.loc[: c["statpers"]]
        if before.empty or at_stat.empty:
            return None
        price = before["close"].iloc[-1]
        consensus = c["medest"] * factor.loc[before.index[-1]] / at_stat.iloc[-1]
        return float((a.value - consensus) / price) if price > 0 else None

    def latest(
        self, permno: int, prices: pd.DataFrame | None, known_as_of: pd.Timestamp
    ) -> tuple[pd.Timestamp | None, float | None]:
        ev = self.events(permno, prices)
        ev = ev[ev["available"] <= known_as_of]
        if ev.empty:
            return None, None
        last = ev.iloc[-1]
        if (known_as_of - last["anndats"]).days > MAX_EVENT_AGE_DAYS:
            return None, None
        day = last["event_day"]
        return (None if pd.isna(day) else day), last["sue"]
