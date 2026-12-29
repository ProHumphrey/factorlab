"""Download the WRDS tables the backtest needs into DATA_DIR/wrds as parquet.

Big tables are pulled one year per query and saved one file per year, so a
download that stops (or a Duo timeout) resumes where it left off: a year already
on disk is skipped unless it's the latest year, which may still be filling in.
Only what the research plan uses is downloaded, with the standard filters applied
on the server.

Licence: WRDS data stays on this machine. DATA_DIR is outside the repo and
.gitignore excludes *.parquet; never commit or share these files.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from .schema import TABLES

COMMON_SHARES = (10, 11)
MAIN_EXCHANGES = (1, 2, 3)   # NYSE, NYSE American, Nasdaq
MIN_FREE_GB = 2.0            # stop rather than fill the disk


@dataclass(frozen=True)
class Dataset:
    table: str            # logical name in schema.TABLES
    yearly: bool          # one query + file per year
    date_column: str | None
    where: str = ""       # extra SQL filter, written against alias t


def _common_stock_filter(names_table: str) -> str:
    return (f"t.permno in (select permno from {names_table} "
            f"where shrcd in {COMMON_SHARES} and exchcd in {MAIN_EXCHANGES})")


DATASETS: dict[str, Dataset] = {
    "crsp_names": Dataset("crsp_names", False, None),
    "crsp_delist": Dataset("crsp_delist", False, None),
    "ccm_link": Dataset("ccm_link", False, None,
                        "t.linktype in ('LU', 'LC') and t.linkprim in ('P', 'C')"),
    "ibes_link": Dataset("ibes_link", False, None),
    "comp_filedate": Dataset("comp_filedate", False, "datadate"),
    "ibes_actuals": Dataset("ibes_actuals", False, "anndats",
                            "t.measure = 'EPS' and t.pdicity = 'QTR'"),
    "comp_fundq": Dataset("comp_fundq", True, "datadate",
                          "t.indfmt = 'INDL' and t.datafmt = 'STD' and t.popsrc = 'D' "
                          "and t.consol = 'C'"),
    "ibes_consensus": Dataset("ibes_consensus", True, "statpers",
                              "t.measure = 'EPS' and t.fiscalp = 'QTR' and t.fpi = '6'"),
    "crsp_daily": Dataset("crsp_daily", True, "date", "{common_stock}"),
}


def build_sql(ds: Dataset, tables: dict[str, str], start: str, end: str) -> tuple[str, tuple]:
    """SELECT for one dataset over [start, end] (dates only apply if it has a date column)."""
    spec = TABLES[ds.table]
    cols = ", ".join(f"t.{c}" for c in spec.columns)
    clauses, params = [], []
    if ds.where:
        clauses.append(ds.where.format(common_stock=_common_stock_filter(tables["crsp_names"])))
    if ds.date_column:
        clauses.append(f"t.{ds.date_column} between %s and %s")
        params += [start, end]
    sql = f"select {cols} from {tables[ds.table]} t"
    if clauses:
        sql += " where " + " and ".join(clauses)
    return sql, tuple(params)


def dataset_path(root: Path, name: str, year: int | None = None) -> Path:
    return root / name / f"{year}.parquet" if year is not None else root / f"{name}.parquet"


def _save(df: pd.DataFrame, path: Path) -> None:
    """Write via a temporary file, so an interrupted write never looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _check_space(root: Path) -> None:
    free = shutil.disk_usage(root).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"only {free:.1f} GB free on the data drive: free up space and "
                         "run this again (finished files are kept)")


def download(
    conn,
    root: Path,
    tables: dict[str, str],
    start_year: int,
    end_year: int,
    only: list[str] | None = None,
    refresh: bool = False,
    progress: Callable[[str], None] = print,
) -> dict[str, int]:
    """Download every dataset (or `only` these); returns rows written per dataset."""
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for name, ds in DATASETS.items():
        if only and name not in only:
            continue
        if ds.table not in tables:
            if TABLES[ds.table].optional:
                progress(f"{name}: not available, skipped (pipeline uses its fallback)")
                continue
            raise RuntimeError(f"{name}: table not resolved; run scripts/wrds_check.py")
        if ds.yearly:
            total = 0
            for year in range(start_year, end_year + 1):
                path = dataset_path(root, name, year)
                if path.exists() and not refresh and year != end_year:
                    continue
                _check_space(root)
                sql, params = build_sql(ds, tables, f"{year}-01-01", f"{year}-12-31")
                df = conn.query(sql, params)
                _save(df, path)
                total += len(df)
                progress(f"{name} {year}: {len(df):,} rows")
            written[name] = total
        else:
            path = dataset_path(root, name)
            if path.exists() and not refresh:
                continue
            sql, params = build_sql(ds, tables, f"{start_year}-01-01", f"{end_year}-12-31")
            _check_space(root)
            df = conn.query(sql, params)
            _save(df, path)
            written[name] = len(df)
            progress(f"{name}: {len(df):,} rows")
    (root / "tables.json").write_text(json.dumps(tables, indent=2))
    return written


def read_dataset(
    root: Path, name: str, years: range | None = None,
    columns: list[str] | None = None, filters: list | None = None,
) -> pd.DataFrame | None:
    """Load a downloaded dataset (all years, or only `years`); None if absent.
    `columns` and `filters` are passed to read_parquet, to keep memory down."""
    if DATASETS[name].yearly:
        paths = sorted((root / name).glob("*.parquet"))
        if years is not None:
            paths = [p for p in paths if int(p.stem) in years]
        if not paths:
            return None
        parts = [pd.read_parquet(p, columns=columns, filters=filters) for p in paths]
        parts = [p for p in parts if not p.empty] or parts[:1]   # an empty year has no types
        return pd.concat(parts, ignore_index=True)
    path = dataset_path(root, name)
    return pd.read_parquet(path, columns=columns, filters=filters) if path.exists() else None
