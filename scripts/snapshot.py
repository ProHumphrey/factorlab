"""Print point-in-time fundamentals for tickers as of a date (from cached facts)."""

from __future__ import annotations

import argparse

import pandas as pd

from factorlab.config import get_settings
from factorlab.edgar.facts import facts_path, load_facts
from factorlab.edgar.universe import lookup_ciks
from factorlab.fundamentals import snapshot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tickers", nargs="+")
    p.add_argument("--as-of", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    args = p.parse_args()

    s = get_settings()
    universe = pd.read_parquet(s.reference_dir / "tickers.parquet")
    for ticker, cik in lookup_ciks(universe, args.tickers).items():
        if not facts_path(s.facts_dir, cik).exists():
            print(f"\n{ticker}: no cached facts, run scripts/fetch_facts.py {ticker}")
            continue
        print(f"\n{ticker} (CIK {cik}) as of {args.as_of}")
        for name, v in snapshot(load_facts(s.facts_dir, cik), args.as_of).items():
            if v is None:
                print(f"  {name:<20} -")
            else:
                print(
                    f"  {name:<20} {v.value:>20,.0f}  period end {v.period_end:%Y-%m-%d}"
                    f"  filed {v.filed:%Y-%m-%d}  {v.method:<10} {v.tag}"
                )


if __name__ == "__main__":
    main()
