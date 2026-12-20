"""Build target weights from the factor scores on a date (plan section 5).

Needs factors_<date>.parquet from compute_factors.py. Places no orders.
"""

from __future__ import annotations

import argparse

import pandas as pd

from factorlab.config import get_settings
from factorlab.portfolio import ConstructionConfig, construct_portfolio
from factorlab.prices.store import load_prices


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--as-of", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    p.add_argument("--holdings", type=int, default=30)
    p.add_argument("--downside-corr", action="store_true", help="variant D")
    p.add_argument("--aum", type=float, default=None, help="variant C, e.g. 1e9")
    args = p.parse_args()

    s = get_settings()
    as_of = pd.Timestamp(args.as_of)
    factors_file = s.factors_dir / f"factors_{as_of:%Y-%m-%d}.parquet"
    if not factors_file.exists():
        p.error(f"run compute_factors.py --as-of {as_of:%Y-%m-%d} first")
    factors = pd.read_parquet(factors_file)
    config = ConstructionConfig(
        n_holdings=args.holdings, downside_only=args.downside_corr, aum=args.aum
    )
    prices = load_prices(
        s.prices_dir, factors["ticker"].head(config.n_candidates * 2).tolist()
    )
    pf = construct_portfolio(factors, prices, as_of, config)

    table = (
        pd.DataFrame({"weight": pf.weights})
        .join(factors.set_index("ticker")[["composite_rank", "sector", "composite"]])
        .sort_values("composite_rank")
    )
    print(table.round(4).to_string())
    print(f"\ncash {pf.cash:.2%} | holdings {len(pf.weights)}")
    print(f"avg pairwise corr: selected {pf.avg_pair_corr:.2f} vs top-{config.n_holdings} "
          f"unscreened {pf.naive_avg_pair_corr:.2f}")
    print("\nSector counts:\n" + table["sector"].value_counts().to_string())
    skipped = pf.decisions[pf.decisions["decision"] == "skipped"]
    print(f"\nSkipped {len(skipped)} candidates:")
    print(skipped[["candidate_rank", "ticker", "reason"]].head(20).to_string(index=False))

    variant = ("D" if args.downside_corr else "B") + (f"_aum{args.aum:.0e}" if args.aum else "")
    out = s.data_dir / "portfolios" / f"portfolio_{as_of:%Y-%m-%d}_{variant}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.reset_index(names="ticker").to_parquet(out, index=False)
    pf.decisions.to_parquet(out.with_name(out.stem + "_decisions.parquet"), index=False)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
