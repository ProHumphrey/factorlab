"""Daily portfolio simulation.

Each day: holdings earn that day's total return and weights drift. On an
execution day, after the day's return, the portfolio trades to its target at the
close and pays costs. Gross and net NAV share the same holdings; net also pays
costs, so their gap is exactly the cost drag.

A held stock with no return on a day earns 0 and is counted in `missing_returns`
(with survivorship-free CRSP data, delisting returns fill these gaps).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .costs import CostModel


@dataclass
class Target:
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    weights: pd.Series  # ticker -> weight; cash = 1 - sum


@dataclass
class SimulationResult:
    daily: pd.DataFrame  # ret_gross, ret_net, cost, turnover, cash, n_holdings, missing_returns
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)  # per execution: ticker, trade, cost

    @property
    def nav(self) -> pd.DataFrame:
        return (1 + self.daily[["ret_gross", "ret_net"]]).cumprod()


def simulate(
    targets: list[Target],
    returns: pd.DataFrame,
    adv: pd.DataFrame | None = None,
    sigma: pd.DataFrame | None = None,
    costs: CostModel | None = None,
    end: pd.Timestamp | str | None = None,
) -> SimulationResult:
    """returns: daily total returns (dates x tickers). adv/sigma: same shape, for costs.
    With costs=None the simulation is cost-free (used for the benchmark)."""
    if not targets:
        raise ValueError("no targets")
    targets = sorted(targets, key=lambda t: t.execution_date)
    by_exec = {t.execution_date: t for t in targets}
    start = targets[0].execution_date
    days = returns.index[(returns.index >= start) & (returns.index <= pd.Timestamp(end or returns.index[-1]))]

    w = pd.Series(dtype=float)  # current holdings weights (fraction of NAV)
    cash = 1.0
    rows, trade_log = [], []
    for day in days:
        # 1. returns on current holdings
        port_ret, missing = 0.0, 0
        if not w.empty:
            r = returns.loc[day].reindex(w.index)
            missing = int(r.isna().sum())
            r = r.fillna(0.0)
            port_ret = float((w * r).sum())
            w = w * (1 + r) / (1 + port_ret)
            cash = cash / (1 + port_ret)

        # 2. trade to target at the close
        cost = turnover = 0.0
        if day in by_exec:
            target = by_exec[day].weights.astype(float)
            target = target[target > 0]
            names = w.index.union(target.index)
            trade = target.reindex(names, fill_value=0.0) - w.reindex(names, fill_value=0.0)
            trade = trade[trade.abs() > 1e-12]
            turnover = float(trade.abs().sum() / 2)
            if costs is not None and not trade.empty:
                per_stock = costs.cost(
                    trade,
                    adv.loc[day] if adv is not None else pd.Series(dtype=float),
                    sigma.loc[day] if sigma is not None else pd.Series(dtype=float),
                )
                cost = float(per_stock.sum())
            else:
                per_stock = pd.Series(0.0, index=trade.index)
            trade_log.append(
                pd.DataFrame({"date": day, "ticker": trade.index, "trade": trade.values,
                              "cost": per_stock.reindex(trade.index).values})
            )
            w = target.copy()
            cash = 1.0 - float(w.sum())

        rows.append(
            {
                "date": day,
                "ret_gross": port_ret,
                "ret_net": (1 + port_ret) * (1 - cost) - 1,
                "cost": cost,
                "turnover": turnover,
                "cash": cash,
                "n_holdings": int((w > 0).sum()),
                "missing_returns": missing,
            }
        )

    daily = pd.DataFrame(rows).set_index("date")
    trades = pd.concat(trade_log, ignore_index=True) if trade_log else pd.DataFrame()
    return SimulationResult(daily=daily, trades=trades)


def returns_panel(prices: dict[str, pd.DataFrame], column: str = "close_adj") -> pd.DataFrame:
    """Wide daily return panel from the price store."""
    px = pd.DataFrame({t: df[column] for t, df in prices.items()}).sort_index()
    return px.pct_change(fill_method=None)


def wide(prices: dict[str, pd.DataFrame], column: str) -> pd.DataFrame:
    return pd.DataFrame({t: df[column] for t, df in prices.items()}).sort_index()
