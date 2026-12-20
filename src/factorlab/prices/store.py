"""One parquet file per ticker under data/prices/daily/.

Adjusted prices change retroactively whenever a new split or dividend happens, so
the store is refreshed by re-downloading the full history rather than appending.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def price_path(prices_dir: Path, ticker: str) -> Path:
    return prices_dir / f"{ticker.upper()}.parquet"


def save_prices(df: pd.DataFrame, prices_dir: Path) -> int:
    prices_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for ticker, g in df.groupby("ticker"):
        g.drop(columns="ticker").sort_values("date").to_parquet(
            price_path(prices_dir, ticker), index=False
        )
        n += 1
    return n


def load_prices(prices_dir: Path, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Ticker -> frame indexed by date. Missing tickers are skipped."""
    if tickers is None:
        paths = sorted(prices_dir.glob("*.parquet"))
    else:
        paths = [p for p in (price_path(prices_dir, t) for t in tickers) if p.exists()]
    return {p.stem: pd.read_parquet(p).set_index("date").sort_index() for p in paths}
