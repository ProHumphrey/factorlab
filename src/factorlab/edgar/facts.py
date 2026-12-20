"""Download SEC company facts and store them as a long, point-in-time table.

Each row is one reported value: the concept, the period it covers (start/end;
start is empty for balance-sheet instants) and the date it was filed. Restated
values appear as extra rows with a later `filed` date, which is what makes
point-in-time queries possible.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from ..fundamentals.concepts import all_tags
from .client import EdgarClient

FACT_COLUMNS = [
    "cik", "taxonomy", "concept", "unit", "start", "end", "val",
    "fy", "fp", "form", "filed", "accn",
]

# Periodic reports only (8-K press-release facts are excluded).
PERIODIC_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT")


def parse_company_facts(
    payload: dict[str, Any],
    tags: set[tuple[str, str]] | None = None,
    forms: tuple[str, ...] | None = PERIODIC_FORMS,
    cik: int | None = None,
) -> pd.DataFrame:
    """Flatten a companyfacts JSON payload into a long DataFrame.

    tags: keep only these (taxonomy, concept) pairs; None keeps everything.
    cik: used when the payload lacks one (some filers' payloads have no facts).
    """
    cik = int(payload.get("cik") or cik or 0)
    rows: list[dict[str, Any]] = []
    for taxonomy, concepts in payload.get("facts", {}).items():
        for concept, body in concepts.items():
            if tags is not None and (taxonomy, concept) not in tags:
                continue
            for unit, observations in body.get("units", {}).items():
                for obs in observations:
                    rows.append(
                        {
                            "cik": cik,
                            "taxonomy": taxonomy,
                            "concept": concept,
                            "unit": unit,
                            "start": obs.get("start"),
                            "end": obs.get("end"),
                            "val": obs.get("val"),
                            "fy": obs.get("fy"),
                            "fp": obs.get("fp"),
                            "form": obs.get("form"),
                            "filed": obs.get("filed"),
                            "accn": obs.get("accn"),
                        }
                    )
    df = pd.DataFrame(rows, columns=FACT_COLUMNS)
    if forms is not None:
        df = df[df["form"].isin(forms)]
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df = df.dropna(subset=["end", "filed", "val"])
    return df.reset_index(drop=True)


def facts_path(facts_dir: Path, cik: int) -> Path:
    return facts_dir / f"CIK{int(cik):010d}.parquet"


def fetch_and_store(
    client: EdgarClient,
    cik: int,
    facts_dir: Path,
    max_age_days: float = 7.0,
    keep_all_tags: bool = False,
) -> Path:
    """Download one company's facts unless a fresh cached copy exists."""
    path = facts_path(facts_dir, cik)
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
        return path
    payload = client.company_facts(cik)
    df = parse_company_facts(payload, tags=None if keep_all_tags else all_tags(), cik=cik)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_facts(facts_dir: Path, cik: int) -> pd.DataFrame:
    return pd.read_parquet(facts_path(facts_dir, cik))
