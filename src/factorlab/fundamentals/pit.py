"""Point-in-time fundamentals from the long company-facts table.

Rules (see README "How point-in-time works"):
- A fact is visible at `as_of` only if `filed <= as_of`. Callers wanting a lag
  (e.g. one trading day, since filings can land after the close) pass an earlier date.
- For each reporting period, the visible version is the latest one filed, from the
  highest-priority tag that reported that period. Pooling a field's tags this way
  bridges companies that switched tags part-way through a year.
- Stocks (balance sheet): value at the most recent period end.
- Flows: trailing twelve months. 10-Qs report year-to-date (cash flow statements
  only report YTD), so TTM = prior fiscal year + current YTD - prior-year YTD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .concepts import FIELDS, Field

ANNUAL_DAYS = (350, 380)  # covers 52/53-week fiscal years
MATCH_TOLERANCE_DAYS = 10
YEAR_DAYS = 364
DEFAULT_MAX_STALENESS_DAYS = 300

Method = Literal["instant", "annual", "ytd_bridge", "latest_period"]


@dataclass(frozen=True)
class PitValue:
    value: float
    period_end: pd.Timestamp
    filed: pd.Timestamp  # latest filing date among the inputs used
    tag: str
    method: Method


def _visible_versions(facts: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Facts filed by as_of, one row per (start, end): best tag, latest filing."""
    df = facts[facts["filed"] <= as_of]
    if df.empty:
        return df
    df = df.copy()
    if "prio" not in df.columns:
        df["prio"] = 0
    df = df.sort_values(
        ["start", "end", "prio", "filed", "accn"],
        ascending=[True, True, False, True, True],
        na_position="first",
    )
    return df.drop_duplicates(["start", "end"], keep="last")


def _tag(row: pd.Series) -> str:
    return f"{row['taxonomy']}:{row['concept']}"


def instant_value(
    facts: pd.DataFrame,
    as_of: pd.Timestamp | str,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> PitValue | None:
    as_of = pd.Timestamp(as_of)
    df = _visible_versions(facts[facts["start"].isna()], as_of)
    if df.empty:
        return None
    row = df.loc[df["end"].idxmax()]
    if (as_of - row["end"]).days > max_staleness_days:
        return None
    return PitValue(float(row["val"]), row["end"], row["filed"], _tag(row), "instant")


def ttm_value(
    facts: pd.DataFrame,
    as_of: pd.Timestamp | str,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> PitValue | None:
    as_of = pd.Timestamp(as_of)
    df = _visible_versions(facts[facts["start"].notna()], as_of)
    if df.empty:
        return None
    df = df.assign(days=(df["end"] - df["start"]).dt.days)

    latest_end = df["end"].max()
    if (as_of - latest_end).days > max_staleness_days:
        return None
    at_end = df[df["end"] == latest_end]
    row = at_end.loc[at_end["days"].idxmax()]  # the YTD figure, not the 3-month one
    lo, hi = ANNUAL_DAYS

    if lo <= row["days"] <= hi:
        return PitValue(float(row["val"]), latest_end, row["filed"], _tag(row), "annual")
    if row["days"] > hi:
        return None

    start, end, days = row["start"], row["end"], row["days"]
    tol = pd.Timedelta(days=MATCH_TOLERANCE_DAYS)
    year = pd.Timedelta(days=YEAR_DAYS)

    annual = df[df["days"].between(lo, hi)]
    prior_fy = annual[(annual["end"] >= start - tol) & (annual["end"] < start)]

    prior_ytd = df[
        ((df["end"] - (end - year)).abs() <= tol)
        & ((df["start"] - (start - year)).abs() <= tol)
        & ((df["days"] - days).abs() <= MATCH_TOLERANCE_DAYS)
    ]
    if prior_fy.empty or prior_ytd.empty:
        return None

    fy = prior_fy.loc[prior_fy["end"].idxmax()]
    py = prior_ytd.loc[(prior_ytd["end"] - (end - year)).abs().idxmin()]
    value = float(fy["val"]) + float(row["val"]) - float(py["val"])
    filed = max(row["filed"], fy["filed"], py["filed"])
    return PitValue(value, end, filed, _tag(row), "ytd_bridge")


def latest_period_value(
    facts: pd.DataFrame,
    as_of: pd.Timestamp | str,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> PitValue | None:
    """Most recent duration value, taking the shortest period ending on that date
    (the quarter rather than the YTD). For averages like weighted shares."""
    as_of = pd.Timestamp(as_of)
    df = _visible_versions(facts[facts["start"].notna()], as_of)
    if df.empty:
        return None
    latest_end = df["end"].max()
    if (as_of - latest_end).days > max_staleness_days:
        return None
    at_end = df[df["end"] == latest_end]
    row = at_end.loc[(at_end["end"] - at_end["start"]).idxmin()]
    return PitValue(float(row["val"]), latest_end, row["filed"], _tag(row), "latest_period")


_METHODS = {"flow": ttm_value, "stock": instant_value, "period_average": latest_period_value}


def _field_facts(facts: pd.DataFrame, field: Field) -> pd.DataFrame:
    """Rows for any of the field's tags, with a priority column (0 = preferred)."""
    parts = []
    for prio, (taxonomy, concept) in enumerate(field.tags):
        sub = facts[
            (facts["taxonomy"] == taxonomy)
            & (facts["concept"] == concept)
            & (facts["unit"] == field.unit)
        ]
        if not sub.empty:
            parts.append(sub.assign(prio=prio))
    if not parts:
        return facts.iloc[0:0].assign(prio=pd.Series(dtype="int64"))
    return pd.concat(parts, ignore_index=True)


def field_value(
    facts: pd.DataFrame,
    field: Field | str,
    as_of: pd.Timestamp | str,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> PitValue | None:
    field = FIELDS[field] if isinstance(field, str) else field
    sub = _field_facts(facts, field)
    if sub.empty:
        return None
    return _METHODS[field.kind](sub, as_of, max_staleness_days)


def snapshot(
    facts: pd.DataFrame,
    as_of: pd.Timestamp | str,
    fields: list[str] | None = None,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> dict[str, PitValue | None]:
    names = fields or list(FIELDS)
    return {n: field_value(facts, n, as_of, max_staleness_days) for n in names}


def cross_section(
    facts_by_cik: dict[int, pd.DataFrame],
    as_of: pd.Timestamp | str,
    fields: list[str] | None = None,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> pd.DataFrame:
    """One row per CIK: each field's value plus `<field>_end` (period end used)."""
    names = fields or list(FIELDS)
    records = []
    for cik, facts in facts_by_cik.items():
        rec: dict[str, object] = {"cik": cik}
        for name, v in snapshot(facts, as_of, names, max_staleness_days).items():
            rec[name] = v.value if v else None
            rec[f"{name}_end"] = v.period_end if v else None
        records.append(rec)
    return pd.DataFrame.from_records(records).set_index("cik")
