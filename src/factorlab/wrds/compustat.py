"""Compustat quarterly fundamentals, point in time, and the CRSP link.

Availability: a fiscal quarter's numbers count as known from its 10-Q/10-K filing
date (comp.co_filedate), the same rule as the EDGAR pipeline. Without a filing
date we assume 90 days after the quarter end, which is conservative (filers have
40-90 days). Values are as Compustat holds them today, so occasionally a later
restatement; Compustat's separate point-in-time product would fix that.

Flows are trailing twelve months: the sum of the last four fiscal quarters, which
must all be known by the date and be consecutive. Cash-flow items are reported
year-to-date (oancfy, capxy), so they're first turned into single quarters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FALLBACK_AVAILABLE_DAYS = 90
MIN_FILING_LAG_DAYS = 10   # an earlier "filing date" is a data error: use the fallback
MAX_STALENESS_DAYS = 300   # same as the EDGAR pipeline

# concepts.FIELDS name -> (column after prepare_fundq, kind)
FIELD_MAP: dict[str, tuple[str, str]] = {
    "revenue": ("saleq", "flow"),
    "operating_income": ("oiadpq", "flow"),
    "net_income": ("niq", "flow"),
    "operating_cash_flow": ("oancfq", "flow"),
    "capex": ("capxq", "flow"),
    "total_assets": ("atq", "instant"),
    "current_liabilities": ("lctq", "instant"),
    "total_liabilities": ("ltq", "instant"),
    "equity": ("ceqq", "instant"),
    "cash": ("cheq", "instant"),
    "long_term_debt": ("dlttq", "instant"),
    "shares_outstanding": ("cshoq", "instant"),   # millions of shares
}
YTD_COLUMNS = {"oancfy": "oancfq", "capxy": "capxq"}


def _quarterly_from_ytd(df: pd.DataFrame, ytd: str) -> pd.Series:
    """Q1 = YTD; later quarters = YTD minus the previous quarter's YTD of the same
    fiscal year (NaN if that quarter is missing)."""
    prev = df.groupby(["gvkey", "fyearq"])[ytd].shift(1)
    prev_q = df.groupby(["gvkey", "fyearq"])["fqtr"].shift(1)
    q = df[ytd] - prev
    q = q.where(prev_q == df["fqtr"] - 1)
    return q.where(df["fqtr"] != 1, df[ytd])


def prepare_fundq(fundq: pd.DataFrame, filedates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clean fundq: one row per gvkey/quarter end, quarterly cash flows, availability date."""
    df = fundq.dropna(subset=["datadate", "fqtr"]).copy()
    df["datadate"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["gvkey", "datadate", "fyearq"]).drop_duplicates(["gvkey", "datadate"], keep="last")
    df = df.sort_values(["gvkey", "fyearq", "fqtr"])
    for ytd, q in YTD_COLUMNS.items():
        df[q] = _quarterly_from_ytd(df, ytd)

    df["available"] = df["datadate"] + pd.Timedelta(days=FALLBACK_AVAILABLE_DAYS)
    if filedates is not None and not filedates.empty:
        f = filedates[filedates["srctype"].astype(str).str.upper().str.startswith("10")]
        first = f.groupby(["gvkey", "datadate"], as_index=False)["filedate"].min()
        first["datadate"] = pd.to_datetime(first["datadate"])
        df = df.merge(first, on=["gvkey", "datadate"], how="left")
        filed = pd.to_datetime(df["filedate"])
        plausible = (filed - df["datadate"]).dt.days >= MIN_FILING_LAG_DAYS
        df["available"] = filed.where(plausible).fillna(df["available"])
        df = df.drop(columns="filedate")
    return df.sort_values(["gvkey", "datadate"]).reset_index(drop=True)


class CompustatFundamentals:
    def __init__(self, prepared: pd.DataFrame):
        self._by_gvkey = {g: d.reset_index(drop=True) for g, d in prepared.groupby("gvkey")}

    def value(self, gvkey, field: str, as_of: pd.Timestamp) -> float | None:
        if field not in FIELD_MAP or gvkey not in self._by_gvkey:
            return None
        column, kind = FIELD_MAP[field]
        known = self._by_gvkey[gvkey]
        known = known[known["available"] <= as_of]
        if known.empty or (as_of - known["datadate"].iloc[-1]).days > MAX_STALENESS_DAYS:
            return None
        if kind == "instant":
            v = known[column].iloc[-1]
            return float(v) if pd.notna(v) else None
        last4 = known.tail(4)
        if len(last4) < 4 or last4[column].isna().any():
            return None
        span = (last4["datadate"].iloc[-1] - last4["datadate"].iloc[0]).days
        if not 250 <= span <= 300:   # four consecutive quarters end ~9 months apart
            return None
        return float(last4[column].sum())


@dataclass
class CcmLink:
    """CRSP permno -> Compustat gvkey on a date (primary links first)."""

    links: pd.DataFrame

    def __post_init__(self):
        lk = self.links.dropna(subset=["lpermno"]).copy()
        lk["lpermno"] = lk["lpermno"].astype("int64")
        lk["linkdt"] = pd.to_datetime(lk["linkdt"])
        lk["linkenddt"] = pd.to_datetime(lk["linkenddt"])
        lk["prio"] = np.where(lk["linkprim"] == "P", 0, 1) + np.where(lk["linktype"] == "LC", 0, 0.5)
        self._by_permno = {p: d.sort_values("prio") for p, d in lk.groupby("lpermno")}

    def gvkey(self, permno: int, as_of: pd.Timestamp):
        d = self._by_permno.get(int(permno))
        if d is None:
            return None
        started = d["linkdt"].isna() | (d["linkdt"] <= as_of)
        not_ended = d["linkenddt"].isna() | (d["linkenddt"] >= as_of)
        d = d[started & not_ended]
        return d["gvkey"].iloc[0] if not d.empty else None
