"""Fama-French 5 factors + momentum, monthly, from Ken French's Data Library.

https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
Public data; values are published in percent and converted to decimals here.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}
_ROW = re.compile(r"^\s*(\d{6})\s*,")


def parse_monthly_csv(text: str) -> pd.DataFrame:
    """First monthly table in a French CSV (YYYYMM rows), stopping at the annual section."""
    lines = text.splitlines()
    header_idx = next(
        i for i, line in enumerate(lines)
        if line.strip().startswith(",") and re.search(r"[A-Za-z]", line)
    )
    columns = [c.strip() for c in lines[header_idx].split(",")[1:]]
    rows = []
    for line in lines[header_idx + 1 :]:
        if not _ROW.match(line):
            break
        parts = [p.strip() for p in line.split(",")]
        rows.append([parts[0]] + [float(p) for p in parts[1 : len(columns) + 1]])
    df = pd.DataFrame(rows, columns=["yyyymm"] + columns)
    df.index = pd.to_datetime(df.pop("yyyymm"), format="%Y%m") + pd.offsets.MonthEnd(0)
    return df / 100.0


def _download(name: str) -> str:
    r = requests.get(BASE + FILES[name], timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def load_factors(cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RMW, CMA, Mom and RF (decimals), month-end index."""
    path = cache_dir / "ff5_mom_monthly.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    ff5 = parse_monthly_csv(_download("ff5"))
    mom = parse_monthly_csv(_download("mom"))
    mom.columns = ["Mom"]
    df = ff5.join(mom, how="inner")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
