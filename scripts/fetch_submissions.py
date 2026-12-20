"""Download SEC submissions (SIC code + filing history) for tickers or --all.

Don't run this at the same time as fetch_facts.py: together they would exceed
SEC's 10 requests/second limit.
"""

from __future__ import annotations

import argparse

import pandas as pd

from factorlab.config import get_settings
from factorlab.edgar import EdgarClient, EdgarNotFound
from factorlab.edgar.submissions import fetch_and_store
from factorlab.edgar.universe import fetch_universe, lookup_ciks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tickers", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--max-age-days", type=float, default=7.0)
    args = p.parse_args()

    s = get_settings()
    client = EdgarClient()
    path = s.reference_dir / "tickers.parquet"
    universe = pd.read_parquet(path) if path.exists() else fetch_universe(client, path)
    if args.all:
        ciks = sorted(universe["cik"].unique())
    elif args.tickers:
        ciks = sorted(set(lookup_ciks(universe, args.tickers).values()))
    else:
        p.error("give tickers or --all")

    ok = missing = failed = 0
    for i, cik in enumerate(ciks, 1):
        try:
            fetch_and_store(client, cik, s.submissions_dir, args.max_age_days)
            ok += 1
        except EdgarNotFound:
            missing += 1
        except Exception as exc:
            failed += 1
            print(f"CIK {cik}: {exc}")
        if i % 250 == 0:
            print(f"{i:,}/{len(ciks):,}")
    print(f"done: {ok} stored, {missing} not found, {failed} failed -> {s.submissions_dir}")


if __name__ == "__main__":
    main()
