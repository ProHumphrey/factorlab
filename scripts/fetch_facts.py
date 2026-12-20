"""Download SEC company facts for tickers (or the whole universe with --all)."""

from __future__ import annotations

import argparse

import pandas as pd

from factorlab.config import get_settings
from factorlab.edgar import EdgarClient, EdgarNotFound
from factorlab.edgar.facts import fetch_and_store
from factorlab.edgar.universe import fetch_universe, lookup_ciks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tickers", nargs="*", help="e.g. AAPL MSFT")
    p.add_argument("--all", action="store_true", help="every NYSE/Nasdaq company (~6k requests)")
    p.add_argument("--max-age-days", type=float, default=7.0, help="re-download if cache older")
    p.add_argument("--all-tags", action="store_true", help="keep every XBRL tag, not just ours")
    args = p.parse_args()

    s = get_settings()
    client = EdgarClient()
    tickers_path = s.reference_dir / "tickers.parquet"
    universe = (
        pd.read_parquet(tickers_path) if tickers_path.exists() else fetch_universe(client, tickers_path)
    )

    if args.all:
        ciks = sorted(universe["cik"].unique())
    elif args.tickers:
        ciks = sorted(set(lookup_ciks(universe, args.tickers).values()))
    else:
        p.error("give tickers or --all")

    ok = missing = failed = 0
    for i, cik in enumerate(ciks, 1):
        try:
            fetch_and_store(client, cik, s.facts_dir, args.max_age_days, args.all_tags)
            ok += 1
        except EdgarNotFound:
            missing += 1  # no XBRL facts (e.g. some funds / new listings)
        except Exception as exc:  # keep going on bulk runs; report at the end
            failed += 1
            print(f"CIK {cik}: {exc}")
        if i % 250 == 0:
            print(f"{i:,}/{len(ciks):,}")
    print(f"done: {ok} stored, {missing} without XBRL facts, {failed} failed -> {s.facts_dir}")


if __name__ == "__main__":
    main()
