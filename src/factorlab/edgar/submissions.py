"""SEC submissions: SIC industry code and filing history per company.

Used for:
- sector classification (SIC -> Fama-French 12 industries), and
- earnings announcement dates: 8-K filings with Item 2.02 ("Results of
  Operations and Financial Condition") are the earnings press releases. They come
  days to weeks before the 10-Q/10-K, so they date the market's reaction properly.

`recent` holds the latest ~1,000 filings, which covers 2016+ for almost every
company. Older pages (`filings.files`) are not fetched yet.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from .client import EdgarClient

KEEP_FORMS = ("8-K", "8-K/A", "10-Q", "10-Q/A", "10-K", "10-K/A")
FILING_COLUMNS = ["cik", "sic", "form", "filing_date", "acceptance", "items"]
MARKET_TZ = "America/New_York"


def parse_submissions(payload: dict[str, Any], cik: int | None = None) -> pd.DataFrame:
    """Flatten a submissions payload to one row per filing (kept forms only)."""
    cik = int(payload.get("cik") or cik or 0)
    sic = pd.to_numeric(payload.get("sic") or None, errors="coerce")
    recent = payload.get("filings", {}).get("recent", {})
    df = pd.DataFrame(
        {
            "form": recent.get("form", []),
            "filing_date": recent.get("filingDate", []),
            "acceptance": recent.get("acceptanceDateTime", []),
            "items": recent.get("items", []),
        }
    )
    df = df[df["form"].isin(KEEP_FORMS)].copy()
    df.insert(0, "cik", cik)
    df.insert(1, "sic", sic)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    # SEC gives acceptance time in Eastern time with a misleading "Z" suffix
    acc = pd.to_datetime(df["acceptance"].str.replace("Z", "", regex=False), errors="coerce")
    df["acceptance"] = acc.dt.tz_localize(MARKET_TZ, ambiguous="NaT", nonexistent="NaT")
    df["items"] = df["items"].fillna("").astype(str)
    return df[FILING_COLUMNS].reset_index(drop=True)


def submissions_path(submissions_dir: Path, cik: int) -> Path:
    return submissions_dir / f"CIK{int(cik):010d}.parquet"


def fetch_and_store(
    client: EdgarClient, cik: int, submissions_dir: Path, max_age_days: float = 7.0
) -> Path:
    path = submissions_path(submissions_dir, cik)
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
        return path
    df = parse_submissions(client.submissions(cik), cik=cik)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_filings(submissions_dir: Path, cik: int) -> pd.DataFrame | None:
    path = submissions_path(submissions_dir, cik)
    return pd.read_parquet(path) if path.exists() else None


def company_sic(filings: pd.DataFrame | None) -> int | None:
    if filings is None or filings.empty or pd.isna(filings["sic"].iloc[0]):
        return None
    return int(filings["sic"].iloc[0])
