"""Score the universe on a date: raw signals, sector-neutral z-scores, composite.

Needs the universe file from build_universe.py for the same date, plus cached
facts, submissions and prices.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import pandas as pd

from factorlab.config import get_settings
from factorlab.edgar.facts import facts_path, load_facts
from factorlab.edgar.submissions import load_filings
from factorlab.factors import SIGNALS, compute_factors
from factorlab.sources import EdgarSource
from factorlab.prices.store import load_prices


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--as-of", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    p.add_argument("--show", type=int, default=25)
    args = p.parse_args()

    s = get_settings()
    as_of = pd.Timestamp(args.as_of)
    universe_file = s.universe_dir / f"universe_{as_of:%Y-%m-%d}.parquet"
    if not universe_file.exists():
        p.error(f"no universe for {as_of:%Y-%m-%d}; run build_universe.py --as-of {as_of:%Y-%m-%d}")
    universe = pd.read_parquet(universe_file)
    prices = load_prices(s.prices_dir, universe["ticker"].tolist())

    @lru_cache(maxsize=None)
    def facts_for(cik: int):
        return load_facts(s.facts_dir, cik) if facts_path(s.facts_dir, cik).exists() else None

    source = EdgarSource(facts_for, lambda cik: load_filings(s.submissions_dir, cik))
    df = compute_factors(universe, source, prices, as_of)
    s.factors_dir.mkdir(parents=True, exist_ok=True)
    out = s.factors_dir / f"factors_{as_of:%Y-%m-%d}.parquet"
    df.to_parquet(out, index=False)

    cols = ["composite_rank", "ticker", "sector", "composite"] + [f"z_{x}" for x in SIGNALS]
    print(df[cols].head(args.show).round(2).to_string(index=False))
    print("\nSignal coverage:")
    for sig in SIGNALS:
        print(f"  {sig:<13} {df[sig].notna().mean():6.1%}")
    print(f"  {'composite':<13} {df['composite'].notna().mean():6.1%}")
    print(f"\n{len(df):,} companies -> {out}")


if __name__ == "__main__":
    main()
