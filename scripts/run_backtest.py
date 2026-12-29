"""Run a backtest: build (or reuse) targets, simulate, report.

Guardrails (docs/research_plan.md section 6):
- A period reaching into the holdout (2015+) needs --final, and the holdout runs once.
- --diagnostics-only runs the full pipeline but prints only mechanical checks
  (turnover, costs, holdings, data gaps): no returns, so nothing is learned about
  performance and nothing is logged as a trial.

--source edgar (default) uses EDGAR + Alpaca, which is survivorship-biased and only
fit for diagnostics; --source wrds uses CRSP + Compustat + I/B/E/S for research.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache

import pandas as pd

from factorlab.backtest import CostModel, Registry, Target, simulate
from factorlab.backtest.costs import rolling_liquidity
from factorlab.backtest.french import load_factors
from factorlab.backtest.metrics import deflated_sharpe, factor_alpha, summary, to_monthly
from factorlab.backtest.schedule import execution_date, signal_dates
from factorlab.backtest.simulate import returns_panel, wide
from factorlab.backtest.targets import build_targets
from factorlab.config import get_settings
from factorlab.edgar.facts import facts_path, load_facts
from factorlab.edgar.submissions import load_filings
from factorlab.factors import EngineConfig
from factorlab.portfolio import ConstructionConfig
from factorlab.prices.store import load_prices
from factorlab.sources import EdgarSource
from factorlab.wrds import WrdsSource, load_wrds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["edgar", "wrds"], default="edgar")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--frequency", choices=["monthly", "annual"], default="monthly")
    p.add_argument("--downside-corr", action="store_true", help="variant D")
    p.add_argument("--no-buffer", action="store_true", help="no hold-rank buffer (pre-2026-12-21 rule)")
    p.add_argument("--hold-rank", type=int, default=ConstructionConfig.hold_rank,
                   help="keep a holding while ranked <= this (default 45; variant G: 60)")
    p.add_argument("--surprise-decay", action="store_true",
                   help="variant E: surprise score fades to zero over 100 days")
    p.add_argument("--smooth", type=int, default=None, metavar="MONTHS",
                   help="variant F: average each score over this many month-ends (3)")
    p.add_argument("--aum", type=float, default=10e6, help="fund size for impact costs")
    p.add_argument("--capacity", action="store_true",
                   help="variant C: cap positions at 5%% of 20-day volume at --aum (use 1e9)")
    p.add_argument("--label", default="")
    p.add_argument("--diagnostics-only", action="store_true")
    p.add_argument("--final", action="store_true", help="the single pre-registered holdout run")
    p.add_argument("--force", action="store_true", help="re-run the holdout (recorded)")
    args = p.parse_args()

    s = get_settings()
    root = s.data_dir / "backtests"
    registry = Registry(root)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if not args.diagnostics_only:
        registry.check(end, args.final, args.force)

    if args.source == "wrds":
        data = load_wrds(s.wrds_dir, start, end)
        prices, source = data.prices, WrdsSource(data)
        targets_dir = root / "targets_wrds"
    else:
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
        targets_dir = root / "targets"
    trading_days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in prices.values()))))
    if trading_days[-1] < end - pd.Timedelta(days=7):
        print(f"note: price data ends {trading_days[-1]:%Y-%m-%d}, before --end")

    if args.smooth and args.frequency != "monthly":
        p.error("--smooth averages month-end scores: use --frequency monthly")
    construction = ConstructionConfig(downside_only=args.downside_corr,
                                     aum=args.aum if args.capacity else None,
                                     hold_rank=None if args.no_buffer else args.hold_rank)
    engine = EngineConfig(surprise_decay_days=100 if args.surprise_decay else None,
                          smooth_months=args.smooth)
    dates = signal_dates(trading_days, start, end, args.frequency)
    targets = build_targets(dates, source, prices, targets_dir, engine, construction)

    # wide tables only for names that were ever in the portfolio or the benchmark
    used = sorted(set().union(*(f["ticker"] for f in targets.values())) & set(prices))
    prices = {t: prices[t] for t in used}
    rets = returns_panel(prices).reindex(trading_days)

    def as_targets(column: str) -> list[Target]:
        out = []
        for d, frame in targets.items():
            ex = execution_date(trading_days, d)
            if ex is not None:
                w = frame.set_index("ticker")[column]
                out.append(Target(d, ex, w[w > 0]))
        return out

    adv, sigma = rolling_liquidity(wide(prices, "close"), wide(prices, "volume"), wide(prices, "close_adj"))
    costs = CostModel(aum=args.aum)
    port = simulate(as_targets("weight"), rets, adv, sigma, costs, end)
    bench = simulate(as_targets("bench_weight"), rets, end=end)
    daily = port.daily

    print(f"\n{len(targets)} rebalances, {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}")
    print(f"avg holdings        {daily['n_holdings'].mean():.1f}")
    print(f"avg cash            {daily['cash'].mean():.2%}")
    years = len(daily) / 252
    print(f"annual turnover     {daily['turnover'].iloc[1:].sum() / years:.0%} (one-way, excl. initial buy)")
    print(f"annual cost drag    {daily['cost'].iloc[1:].sum() / years * 1e4:.0f} bps at AUM ${args.aum:,.0f}")
    print(f"missing returns     {int(daily['missing_returns'].sum())} position-days")
    if args.diagnostics_only:
        print("\n(diagnostics only: performance not computed, no trial recorded)")
        return

    ff = load_factors(root / "reference")
    monthly_net = to_monthly(daily["ret_net"])
    month_of_day = daily.index + pd.offsets.MonthEnd(0)
    rf_daily = pd.Series(ff["RF"].reindex(month_of_day).to_numpy() / 21, index=daily.index)
    stats_net = summary(daily["ret_net"], bench.daily["ret_gross"], rf_daily, daily["turnover"])
    stats_gross = summary(daily["ret_gross"], bench.daily["ret_gross"], rf_daily)
    reg = factor_alpha(monthly_net, ff)

    config = {"source": args.source, "construction": asdict(construction), "engine": asdict(engine), "costs": asdict(costs),
              "frequency": args.frequency, "start": start, "end": end}
    run_id = registry.record(args.label, config, start, end, monthly_net, args.final, args.force)
    dsr = deflated_sharpe(monthly_net, registry.trial_sharpes())

    print("\n             gross      net")
    for k in ["cagr", "vol", "sharpe", "sortino", "max_drawdown", "excess_return", "information_ratio"]:
        print(f"{k:<18} {stats_gross[k]:>8.3f} {stats_net[k]:>8.3f}")
    print(f"benchmark cagr     {stats_net['benchmark_cagr']:.3f}")
    print(f"\nFF5+Mom alpha (net, annualised) {reg.params['alpha'] * 12:.2%}  "
          f"t={reg.tstats['alpha']:.2f}  (Newey-West, {reg.lags} lags, {reg.nobs} months)")
    print("loadings: " + ", ".join(f"{k} {v:.2f}" for k, v in reg.params.drop("alpha").items()))
    print(f"Deflated Sharpe probability {dsr:.3f} over {len(registry.trial_sharpes())} trials")
    print(f"\nrun {run_id} recorded in {registry.trials_path}")
    out = root / "runs" / f"{run_id}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.join(bench.daily["ret_gross"].rename("bench_ret")).to_parquet(out)


if __name__ == "__main__":
    main()
