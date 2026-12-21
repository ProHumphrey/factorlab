"""Live paper trading, monthly. Paper accounts only.

  plan       after the close on the last trading day of a month: refresh data and
             compute target weights for that signal date (no orders).
  trade      next trading day, before 15:45 ET: turn targets into market-on-close
             orders. Dry run unless --submit.
  status     account, positions and drift from the latest targets.
  reconcile  after the close on execution day: record fills and slippage vs the
             official close, and update the daily equity history.

Everything is written under data/live/<signal date>/.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache

import pandas as pd
from alpaca.trading.enums import QueryOrderStatus

from factorlab.config import get_settings
from factorlab.edgar import EdgarClient, EdgarNotFound
from factorlab.edgar import facts as edgar_facts
from factorlab.edgar import submissions as edgar_subs
from factorlab.factors import EngineConfig, compute_factors
from factorlab.sources import EdgarSource
from factorlab.live.broker import MARKET_TZ, PaperBroker
from factorlab.live.calendar import latest_signal_date, next_trading_day, trading_days_late
from factorlab.live.orders import OrderPolicy, SafetyError, orders_frame, plan_orders
from factorlab.portfolio import ConstructionConfig, construct_portfolio
from factorlab.prices.alpaca_bars import fetch_daily_prices
from factorlab.prices.store import load_prices, save_prices
from factorlab.universe.ranking import median_dollar_volume

s = get_settings()


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=MARKET_TZ)


def _calendar(broker: PaperBroker) -> pd.DatetimeIndex:
    today = _now().tz_localize(None).normalize()
    return broker.trading_days(today - pd.Timedelta(days=400), today + pd.Timedelta(days=30))


def _plan_dir(signal: pd.Timestamp):
    return s.live_dir / f"{signal:%Y-%m-%d}"


def _latest_plan() -> pd.Timestamp:
    plans = sorted(p.name for p in s.live_dir.glob("????-??-??") if (p / "targets.parquet").exists())
    if not plans:
        raise SystemExit("no plan yet: run `live.py plan` first")
    return pd.Timestamp(plans[-1])


# --- plan ------------------------------------------------------------------------

def refresh_data(tickers_map: pd.DataFrame, pool: list[str], signal: pd.Timestamp) -> None:
    """Re-download prices (full history: adjustments change) for the candidate pool,
    plus facts and filings for their companies."""
    end = min(_now().tz_convert("UTC") - pd.Timedelta(minutes=16),
              (signal + pd.Timedelta(days=1)).tz_localize(MARKET_TZ).tz_convert("UTC"))
    print(f"refreshing prices for {len(pool):,} tickers through {signal:%Y-%m-%d} ...")
    from factorlab.prices.alpaca_bars import make_data_client
    for batch in fetch_daily_prices(make_data_client(s), pool, "2016-01-01", end.tz_localize(None)):
        save_prices(batch, s.prices_dir)

    ciks = sorted(set(tickers_map[tickers_map["ticker"].isin(pool)]["cik"]))
    print(f"refreshing SEC facts and filings for {len(ciks):,} companies ...")
    client = EdgarClient()
    for cik in ciks:
        for module, folder in ((edgar_facts, s.facts_dir), (edgar_subs, s.submissions_dir)):
            try:
                module.fetch_and_store(client, cik, folder, max_age_days=1)
            except EdgarNotFound:
                pass


def cmd_plan(args: argparse.Namespace) -> None:
    broker = PaperBroker(s)
    days = _calendar(broker)
    now = _now()
    as_of = now.tz_localize(None).normalize()
    if (now.hour, now.minute) < (16, 20):  # today's close not final in the data yet
        as_of -= pd.Timedelta(days=1)
    signal = pd.Timestamp(args.date) if args.date else latest_signal_date(as_of, days)
    if args.only_on_schedule and (_plan_dir(signal) / "targets.parquet").exists():
        print(f"plan for {signal:%Y-%m-%d} already exists: nothing to do")
        return
    print(f"signal date {signal:%Y-%m-%d}, executes {next_trading_day(signal, days):%Y-%m-%d}")

    tickers_map = pd.read_parquet(s.reference_dir / "tickers.parquet")
    positions = broker.state().positions
    held = list(positions[positions > 0].index)  # for the hold_rank buffer
    if not args.no_refresh:
        cached = load_prices(s.prices_dir)
        pool = {t for t, df in cached.items()
                if (median_dollar_volume(df, signal, 60) or 0) >= args.pool_min_dollar_volume}
        pool |= set(held)
        refresh_data(tickers_map, sorted(pool), signal)

    prices = load_prices(s.prices_dir)

    @lru_cache(maxsize=None)
    def facts_for(cik: int):
        p = edgar_facts.facts_path(s.facts_dir, cik)
        return edgar_facts.load_facts(s.facts_dir, cik) if p.exists() else None

    source = EdgarSource(facts_for, lambda c: edgar_subs.load_filings(s.submissions_dir, c), tickers_map)
    uni = source.universe(prices, signal)
    fac = compute_factors(uni, source, prices, signal, EngineConfig())
    pf = construct_portfolio(fac, prices, signal, ConstructionConfig(), incumbents=held)

    out = _plan_dir(signal)
    out.mkdir(parents=True, exist_ok=True)
    pf.weights.rename("weight").rename_axis("ticker").reset_index().to_parquet(out / "targets.parquet", index=False)
    fac.to_parquet(out / "factors.parquet", index=False)
    uni.to_parquet(out / "universe.parquet", index=False)
    pf.decisions.to_parquet(out / "decisions.parquet", index=False)
    (out / "meta.json").write_text(json.dumps({
        "signal_date": f"{signal:%Y-%m-%d}", "created": now.isoformat(timespec="seconds"),
        "universe": len(uni), "holdings": len(pf.weights),
        "avg_pair_corr": pf.avg_pair_corr, "naive_avg_pair_corr": pf.naive_avg_pair_corr,
    }, indent=2))
    view = fac.set_index("ticker").loc[pf.weights.index, ["composite_rank", "sector", "composite"]]
    print(view.assign(weight=pf.weights).round(3).to_string())
    print(f"\n{len(pf.weights)} holdings from a universe of {len(uni)} -> {out}")


# --- trade -------------------------------------------------------------------------

def cmd_trade(args: argparse.Namespace) -> None:
    broker = PaperBroker(s)
    days = _calendar(broker)
    signal = pd.Timestamp(args.signal_date) if args.signal_date else _latest_plan()
    today = _now().tz_localize(None).normalize()
    if args.only_on_schedule and args.submit:
        raise SystemExit("--submit is never run on a schedule: review the dry run and submit yourself")
    late = trading_days_late(signal, today, days)
    if args.only_on_schedule and late != 0:
        print(f"not an execution day for plan {signal:%Y-%m-%d} "
              f"(executes {next_trading_day(signal, days):%Y-%m-%d}): nothing to do")
        return
    if late < 0:
        raise SystemExit(f"too early: plan for {signal:%Y-%m-%d} executes "
                         f"{next_trading_day(signal, days):%Y-%m-%d}")
    if late > 0 and not args.allow_late:
        raise SystemExit(f"{late} trading day(s) late for plan {signal:%Y-%m-%d}; "
                         "pass --allow-late to trade anyway (recorded)")

    targets = pd.read_parquet(_plan_dir(signal) / "targets.parquet").set_index("ticker")["weight"]
    state = broker.state()
    need = [t for t in targets.index if t not in state.prices.index]
    prices = pd.concat([state.prices, broker.latest_prices(need)])
    blocked = broker.untradable([t for t in targets.index if t not in state.positions.index])
    if blocked:
        print(f"not tradable on Alpaca, left in cash: {blocked}")
        targets = targets.drop(blocked)

    orders = plan_orders(targets, state.positions, prices, state.equity, state.cash, OrderPolicy())
    table = orders_frame(orders)
    out = _plan_dir(signal)
    table.to_csv(out / "orders_planned.csv", index=False)
    print(table[["ticker", "side", "qty", "price", "value", "current_weight", "target_weight", "reason"]]
          .round(4).to_string(index=False))
    buys, sells = table.loc[table.side == "buy", "value"].sum(), table.loc[table.side == "sell", "value"].sum()
    print(f"\nequity ${state.equity:,.0f} | buys ${buys:,.0f} | sells ${sells:,.0f} | "
          f"{len(table)} orders | late by {late} day(s)")
    if not args.submit:
        print("\ndry run: no orders sent. Re-run with --submit to place market-on-close orders.")
        return
    result = broker.submit(orders, f"{signal:%Y%m%d}")
    result.to_csv(out / "orders_submitted.csv", index=False)
    print(result["status"].value_counts().to_string())
    (out / "execution.json").write_text(json.dumps(
        {"submitted": _now().isoformat(timespec="seconds"), "late_days": late}, indent=2))


# --- status / reconcile ----------------------------------------------------------

def cmd_status(args: argparse.Namespace) -> None:
    broker = PaperBroker(s)
    state = broker.state()
    print(f"equity ${state.equity:,.2f} | cash ${state.cash:,.2f} | {state.status}")
    weights = (state.positions * state.prices / state.equity).rename("weight_now")
    try:
        signal = _latest_plan()
        tgt = pd.read_parquet(_plan_dir(signal) / "targets.parquet").set_index("ticker")["weight"]
        table = pd.concat([weights, tgt.rename("target")], axis=1).fillna(0.0)
        table["drift"] = table["weight_now"] - table["target"]
        print(f"targets from plan {signal:%Y-%m-%d}")
        print(table.sort_values("target", ascending=False).round(4).to_string())
    except SystemExit:
        print(weights.round(4).to_string() if not weights.empty else "no positions")


def cmd_reconcile(args: argparse.Namespace) -> None:
    broker = PaperBroker(s)
    signal = pd.Timestamp(args.signal_date) if args.signal_date else _latest_plan()
    after = signal.tz_localize(MARKET_TZ).tz_convert("UTC").to_pydatetime()
    tag = f"fl-{signal:%Y%m%d}-"
    orders = [o for o in broker.our_orders(QueryOrderStatus.ALL, after) if o.client_order_id.startswith(tag)]
    rows = [{
        "ticker": o.symbol.replace(".", "-"), "side": str(o.side.value), "status": str(o.status.value),
        "qty": float(o.qty or 0), "filled_qty": float(o.filled_qty or 0),
        "fill_price": float(o.filled_avg_price) if o.filled_avg_price else None,
        "filled_at": o.filled_at,
    } for o in orders]
    fills = pd.DataFrame(rows)
    if fills.empty:
        print(f"no orders found for plan {signal:%Y-%m-%d}")
    else:
        prices = load_prices(s.prices_dir, fills["ticker"].tolist())
        def official_close(row):
            if row["filled_at"] is None or row["ticker"] not in prices:
                return None
            d = pd.Timestamp(row["filled_at"]).tz_convert(MARKET_TZ).tz_localize(None).normalize()
            px = prices[row["ticker"]]["close"]
            return float(px.loc[d]) if d in px.index else None
        fills["official_close"] = fills.apply(official_close, axis=1)
        sign = fills["side"].map({"buy": 1, "sell": -1})
        fills["slippage_bps"] = sign * (fills["fill_price"] / fills["official_close"] - 1) * 1e4
        fills.to_parquet(_plan_dir(signal) / "fills.parquet", index=False)
        print(fills.drop(columns="filled_at").round(2).to_string(index=False))
        print(f"\nstatus: {fills['status'].value_counts().to_dict()}")
        if fills["slippage_bps"].notna().any():
            print(f"mean slippage vs official close: {fills['slippage_bps'].mean():.1f} bps "
                  "(close prices refresh at the next `plan`)")
    eq = broker.equity_history(signal - pd.Timedelta(days=400))
    s.live_dir.mkdir(parents=True, exist_ok=True)
    eq.to_frame().to_parquet(s.live_dir / "equity.parquet")
    print(f"equity history: {len(eq)} days -> {s.live_dir / 'equity.parquet'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--date", help="signal date override (YYYY-MM-DD)")
    a.add_argument("--no-refresh", action="store_true", help="use cached data as-is")
    a.add_argument("--pool-min-dollar-volume", type=float, default=5e6,
                   help="refresh tickers trading at least this much (cached median)")
    a.add_argument("--only-on-schedule", action="store_true",
                   help="exit quietly if the latest signal date already has a plan")
    a.set_defaults(fn=cmd_plan)
    b = sub.add_parser("trade")
    b.add_argument("--signal-date")
    b.add_argument("--submit", action="store_true", help="actually send orders (paper)")
    b.add_argument("--allow-late", action="store_true")
    b.add_argument("--only-on-schedule", action="store_true",
                   help="exit quietly unless today is the plan's execution day")
    b.set_defaults(fn=cmd_trade)
    c = sub.add_parser("status")
    c.set_defaults(fn=cmd_status)
    d = sub.add_parser("reconcile")
    d.add_argument("--signal-date")
    d.add_argument("--only-on-schedule", action="store_true", help="accepted for symmetry; always runs")
    d.set_defaults(fn=cmd_reconcile)
    args = p.parse_args()
    try:
        args.fn(args)
    except SafetyError as exc:
        raise SystemExit(f"SAFETY STOP: {exc}")


if __name__ == "__main__":
    main()
