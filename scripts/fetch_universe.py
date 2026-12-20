"""Download SEC's ticker -> CIK map (NYSE + Nasdaq) to data/reference/tickers.parquet."""

from __future__ import annotations

from factorlab.config import get_settings
from factorlab.edgar import EdgarClient
from factorlab.edgar.universe import fetch_universe


def main() -> None:
    s = get_settings()
    out = s.reference_dir / "tickers.parquet"
    df = fetch_universe(EdgarClient(), out)
    print(f"{len(df):,} tickers ({df['cik'].nunique():,} companies) -> {out}")
    print(df["exchange"].value_counts().to_string())


if __name__ == "__main__":
    main()
