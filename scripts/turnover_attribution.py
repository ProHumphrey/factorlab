"""Which signal drives turnover? Diagnostics only: uses scores and holdings, never returns.

Reads the cached backtest targets (holdings per month) and recomputes the factor
scores for the same dates, caching them under DATA_DIR/backtests/factors/<key>/.
Reports, per signal:

1. Score persistence: month-over-month Spearman correlation of each z-score
   across names in the universe both months (1 = ranks never move).
2. Stand-alone turnover: share of a top-30 portfolio ranked on that signal alone
   that is replaced each month (no buffer, no correlation screen).
3. Exit attribution: for every holding sold because its rank fell below the
   buffer, the composite drop split exactly into each signal's contribution
   (composite = sum of w_k * z_k / sum of available w). A signal that goes
   missing (e.g. a surprise older than 100 days) shows as its contribution
   falling to zero, with the reweighting spread over the others.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from factorlab.backtest.schedule import signal_dates
from factorlab.backtest.simulate import returns_panel
from factorlab.backtest.targets import config_key
from factorlab.config import get_settings
from factorlab.edgar.facts import facts_path, load_facts
from factorlab.edgar.submissions import load_filings
from factorlab.factors import EngineConfig, compute_factors
from factorlab.factors.engine import SIGNALS
from factorlab.portfolio import ConstructionConfig
from factorlab.prices.store import load_prices
from factorlab.sources import EdgarSource

UNIVERSE = {"top_n": 1000, "min_median_dollar_volume": 10e6}


def contributions(fac: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Each signal's share of the composite: w_k z_k / sum of available w."""
    z = fac[[f"z_{s}" for s in SIGNALS]].to_numpy(dtype=float)
    w = np.array([weights[s] for s in SIGNALS])
    avail = ~np.isnan(z)
    wsum = (avail * w).sum(axis=1, keepdims=True)
    c = np.where(avail, z * w, 0.0) / np.where(wsum > 0, wsum, np.nan)
    return pd.DataFrame(c, index=fac["ticker"], columns=list(SIGNALS))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2026-11-30")
    p.add_argument("--n", type=int, default=30, help="portfolio size for stand-alone turnover")
    args = p.parse_args()

    s = get_settings()
    root = s.data_dir / "backtests"
    engine, construction = EngineConfig(), ConstructionConfig()
    targets_dir = root / "targets" / config_key(engine, construction, UNIVERSE)
    if not targets_dir.exists():
        raise SystemExit(f"no cached targets at {targets_dir}: run run_backtest.py --diagnostics-only first")
    factors_dir = root / "factors" / config_key(engine, ConstructionConfig(hold_rank=None), UNIVERSE)
    factors_dir.mkdir(parents=True, exist_ok=True)

    print("loading prices ...")
    prices = load_prices(s.prices_dir)
    tickers = pd.read_parquet(s.reference_dir / "tickers.parquet")

    @lru_cache(maxsize=None)
    def facts_for(cik: int):
        return load_facts(s.facts_dir, cik) if facts_path(s.facts_dir, cik).exists() else None

    @lru_cache(maxsize=None)
    def filings_for(cik: int):
        return load_filings(s.submissions_dir, cik)

    source = EdgarSource(facts_for, filings_for, tickers)
    dates = signal_dates(returns_panel(prices).index, pd.Timestamp(args.start), pd.Timestamp(args.end), "monthly")

    facs: dict[pd.Timestamp, pd.DataFrame] = {}
    holds: dict[pd.Timestamp, set[str]] = {}
    for i, d in enumerate(dates, 1):
        tp = targets_dir / f"{d:%Y-%m-%d}.parquet"
        if not tp.exists():
            continue
        t = pd.read_parquet(tp)
        holds[d] = set(t.loc[t["weight"] > 0, "ticker"])
        fp = factors_dir / f"{d:%Y-%m-%d}.parquet"
        if fp.exists():
            facs[d] = pd.read_parquet(fp)
        else:
            uni = source.universe(prices, d, **UNIVERSE)
            facs[d] = compute_factors(uni, source, prices, d, engine)
            facs[d].to_parquet(fp, index=False)
            print(f"[{i}/{len(dates)}] {d:%Y-%m-%d} scored", flush=True)

    ds = sorted(facs)
    persistence = {k: [] for k in [*SIGNALS, "composite"]}
    standalone = {k: [] for k in [*SIGNALS, "composite"]}
    exits = []
    reasons = {"rank below buffer": 0, "left universe": 0, "no composite (<3 signals)": 0,
               "within buffer (correlation screen)": 0}
    for prev, cur in zip(ds, ds[1:]):
        a, b = facs[prev].set_index("ticker"), facs[cur].set_index("ticker")
        both = a.index.intersection(b.index)
        for k in persistence:
            col = k if k == "composite" else f"z_{k}"
            x, y = a.loc[both, col], b.loc[both, col]
            ok = x.notna() & y.notna()
            persistence[k].append(x[ok].rank().corr(y[ok].rank()))
            top_a = set(a[col].dropna().nlargest(args.n).index)
            top_b = set(b[col].dropna().nlargest(args.n).index)
            standalone[k].append(len(top_a - top_b) / args.n)

        ca, cb = contributions(facs[prev], engine.weights), contributions(facs[cur], engine.weights)
        for t in holds[prev] - holds[cur]:
            if t not in b.index:
                reasons["left universe"] += 1
            elif pd.isna(b.at[t, "composite"]):
                reasons["no composite (<3 signals)"] += 1
            elif b.at[t, "composite_rank"] > construction.hold_rank:
                reasons["rank below buffer"] += 1
                exits.append((cb.loc[t] - ca.loc[t]).rename(t))
            else:
                reasons["within buffer (correlation screen)"] += 1

    n_months = len(ds) - 1
    print(f"\n{n_months} month-on-month changes, {ds[0]:%Y-%m} to {ds[-1]:%Y-%m}\n")
    print("Why holdings were sold")
    total = sum(reasons.values())
    for r, n in reasons.items():
        print(f"  {r:<36} {n:>5}  {n / total:6.1%}")

    table = pd.DataFrame({
        "weight": {**engine.weights, "composite": 1.0},
        "rank_corr": {k: np.nanmean(v) for k, v in persistence.items()},
        "standalone_turnover": {k: np.mean(v) * 12 for k, v in standalone.items()},
    })
    if exits:
        dc = pd.DataFrame(exits)
        drop = dc.sum(axis=1)
        table["exit_drop_share"] = (dc.sum() / drop.sum()).reindex(table.index)
        table["exit_main_cause"] = (dc.idxmin(axis=1).value_counts() / len(dc)).reindex(table.index)
        print(f"\n{len(dc)} rank exits: mean composite change {drop.mean():+.2f}")
    print("\nrank_corr            month-on-month Spearman of the score (higher = steadier)")
    print("standalone_turnover  one-way annual turnover of a top-30 on that score alone")
    print("exit_drop_share      share of the composite drop of sold names, by signal")
    print("exit_main_cause      share of sold names whose biggest fall was that signal\n")
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    print("\n(diagnostics only: no returns used)")


if __name__ == "__main__":
    main()
