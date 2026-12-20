"""Ticker -> CIK map from SEC, filtered to major US exchanges."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .client import EdgarClient

MAJOR_EXCHANGES = ("NYSE", "Nasdaq")


def parse_tickers_exchange(
    payload: dict[str, Any], exchanges: tuple[str, ...] | None = MAJOR_EXCHANGES
) -> pd.DataFrame:
    df = pd.DataFrame(payload["data"], columns=payload["fields"])
    df = df.rename(columns=str.lower)[["cik", "name", "ticker", "exchange"]]
    df["cik"] = df["cik"].astype("int64")
    df["ticker"] = df["ticker"].str.upper()
    if exchanges is not None:
        df = df[df["exchange"].isin(exchanges)]
    return df.drop_duplicates("ticker").reset_index(drop=True)


def fetch_universe(client: EdgarClient, out_path: Path | None = None) -> pd.DataFrame:
    df = parse_tickers_exchange(client.company_tickers_exchange())
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df


def lookup_ciks(universe: pd.DataFrame, tickers: list[str]) -> dict[str, int]:
    """Map tickers to CIKs; raises KeyError listing any unknown tickers."""
    by_ticker = universe.set_index("ticker")["cik"]
    wanted = [t.upper() for t in tickers]
    missing = [t for t in wanted if t not in by_ticker.index]
    if missing:
        raise KeyError(f"Tickers not in SEC universe: {', '.join(missing)}")
    return {t: int(by_ticker[t]) for t in wanted}
