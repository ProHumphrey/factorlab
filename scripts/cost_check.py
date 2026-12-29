"""Cost check (docs/research_plan.md section 6): a recorded run at other half-spreads.

    uv run python scripts/cost_check.py              # latest recorded run
    uv run python scripts/cost_check.py --run <id>

Reads the run's saved daily series, so it simulates nothing new and records no trial.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from factorlab.backtest import Registry
from factorlab.backtest.costs import recost
from factorlab.backtest.french import load_factors
from factorlab.backtest.metrics import factor_alpha, summary, to_monthly
from factorlab.config import get_settings

CHECK_BPS = (10.0, 20.0)   # fixed in the research plan


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run id from trials.csv (default: the latest)")
    args = p.parse_args()

    root = get_settings().data_dir / "backtests"
    path = Registry(root).trials_path
    if not path.exists():
        raise SystemExit("no recorded runs yet: run scripts/run_backtest.py first")
    trials = pd.read_csv(path, dtype={"run_id": str})
    trial = trials[trials["run_id"] == args.run] if args.run else trials.tail(1)
    if trial.empty:
        raise SystemExit(f"run {args.run} is not in {path}")
    trial = trial.iloc[0]
    base = float(json.loads(trial["config"])["costs"]["half_spread_bps"])
    daily = pd.read_parquet(root / "runs" / f"{trial['run_id']}.parquet")
    ff = load_factors(root / "reference")
    rf = pd.Series(ff["RF"].reindex(daily.index + pd.offsets.MonthEnd(0)).to_numpy() / 21, index=daily.index)

    rows = {}
    for bps in (base, *CHECK_BPS):
        net = recost(daily, bps, base)
        st = summary(net, daily["bench_ret"], rf)
        reg = factor_alpha(to_monthly(net), ff)
        rows[f"{bps:g} bps" + (" (main)" if bps == base else "")] = {
            "cagr": st["cagr"], "sharpe": st["sharpe"], "excess_return": st["excess_return"],
            "alpha": reg.params["alpha"] * 12, "alpha_t": reg.tstats["alpha"],
        }
    print(f"run {trial['run_id']}  {trial['label']}  {trial['start']} to {trial['end']}")
    print("net of costs, by half-spread:\n")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n(cost check only: no trial recorded, not used to choose between variants)")


if __name__ == "__main__":
    main()
