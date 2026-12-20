"""Rank the investable universe on a date from cached facts and prices.

Needs: scripts/fetch_universe.py, fetch_facts.py --all, fetch_prices.py --all.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import pandas as pd

from factorlab.config import get_settings
from factorlab.edgar.facts import facts_path, load_facts
from factorlab.prices.store import load_prices
from factorlab.universe import rank_universe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--as-of", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    p.add_argument("--top", type=int, default=1000)
    p.add_argument("--min-dollar-volume", type=float, default=10e6)
    p.add_argument("--show", type=int, default=25, help="rows to print")
    args = p.parse_args()

    s = get_settings()
    tickers = pd.read_parquet(s.reference_dir / "tickers.parquet")
    prices = load_prices(s.prices_dir)

    @lru_cache(maxsize=None)
    def facts_for(cik: int) -> pd.DataFrame | None:
        return load_facts(s.facts_dir, cik) if facts_path(s.facts_dir, cik).exists() else None

    df = rank_universe(
        tickers, facts_for, prices, args.as_of, args.top, args.min_dollar_volume
    )
    s.universe_dir.mkdir(parents=True, exist_ok=True)
    out = s.universe_dir / f"universe_{pd.Timestamp(args.as_of):%Y-%m-%d}.parquet"
    df.to_parquet(out, index=False)

    view = df.head(args.show).assign(
        market_cap_bn=lambda d: (d["market_cap"] / 1e9).round(1),
        dollar_vol_mn=lambda d: (d["median_dollar_volume"] / 1e6).round(0),
    )[["rank", "ticker", "name", "market_cap_bn", "dollar_vol_mn", "shares_tag"]]
    print(view.to_string(index=False))
    print(f"\n{len(df):,} companies -> {out}")


if __name__ == "__main__":
    main()
