"""Turn target weights + current positions into whole-share orders.

Whole shares because market-on-close orders can't be fractional on Alpaca. Long
only. Small adjustments below a threshold are skipped to avoid churn; positions no
longer in the target are always sold in full. Safety limits raise instead of
trading, so a bug or bad data can't produce an outsized order.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd


class SafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class OrderPolicy:
    cash_buffer: float = 0.01  # keep 1% in cash for price moves before the close
    min_trade_value: float = 200.0  # $ ...
    min_trade_pct: float = 0.002  # ... or 0.2% of equity, whichever is larger
    max_order_pct: float = 0.15  # no single order above 15% of equity
    max_gross_trade_pct: float = 2.05  # full replacement of the book = 2.0


@dataclass(frozen=True)
class PlannedOrder:
    ticker: str
    side: str  # "buy" | "sell"
    qty: int
    price: float
    value: float
    current_weight: float
    target_weight: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def plan_orders(
    targets: pd.Series,
    positions: pd.Series,
    prices: pd.Series,
    equity: float,
    cash: float,
    policy: OrderPolicy = OrderPolicy(),
) -> list[PlannedOrder]:
    """targets: ticker -> weight. positions: ticker -> shares held. prices: latest."""
    if equity <= 0:
        raise SafetyError(f"equity is {equity}")
    if (positions < 0).any():
        raise SafetyError(f"short positions found: {list(positions[positions < 0].index)}")
    if targets.sum() > 1 + 1e-9 or (targets < 0).any():
        raise SafetyError("targets must be long-only and sum to at most 1")

    targets = targets[targets > 0]
    names = sorted(set(targets.index) | set(positions[positions > 0].index))
    missing = [t for t in names if not (t in prices.index and prices[t] > 0)]
    if missing:
        raise SafetyError(f"no price for {missing}")

    investable = equity * (1 - policy.cash_buffer)
    threshold = max(policy.min_trade_value, policy.min_trade_pct * equity)
    orders: list[PlannedOrder] = []
    for t in names:
        px = float(prices[t])
        held = float(positions.get(t, 0.0))
        w_now = held * px / equity
        w_tgt = float(targets.get(t, 0.0))
        if w_tgt == 0 and held > 0:
            orders.append(PlannedOrder(t, "sell", int(math.floor(held)), px,
                                       math.floor(held) * px, w_now, 0.0, "exit"))
            continue
        delta = w_tgt * investable - held * px
        if abs(delta) < threshold:
            continue
        qty = int(math.floor(abs(delta) / px))
        if delta < 0:
            qty = min(qty, int(math.floor(held)))
        if qty == 0:
            continue
        side = "buy" if delta > 0 else "sell"
        reason = "enter" if held == 0 else ("add" if side == "buy" else "trim")
        orders.append(PlannedOrder(t, side, qty, px, qty * px, w_now, w_tgt, reason))

    orders = [o for o in orders if o.qty > 0]
    _check_limits(orders, equity, cash, policy)
    return orders


def _check_limits(orders: list[PlannedOrder], equity: float, cash: float, policy: OrderPolicy) -> None:
    big = [o.ticker for o in orders if o.value > policy.max_order_pct * equity]
    if big:
        raise SafetyError(f"orders above {policy.max_order_pct:.0%} of equity: {big}")
    gross = sum(o.value for o in orders)
    if gross > policy.max_gross_trade_pct * equity:
        raise SafetyError(f"gross trading {gross / equity:.0%} of equity exceeds limit")
    buys = sum(o.value for o in orders if o.side == "buy")
    sells = sum(o.value for o in orders if o.side == "sell")
    if buys > cash + sells + 1e-6:
        raise SafetyError(
            f"buys ${buys:,.0f} exceed cash ${cash:,.0f} + sells ${sells:,.0f}: would use margin"
        )


def orders_frame(orders: list[PlannedOrder]) -> pd.DataFrame:
    cols = list(PlannedOrder.__dataclass_fields__)
    return pd.DataFrame([o.to_dict() for o in orders], columns=cols)


def client_order_id(tag: str, order: PlannedOrder) -> str:
    """Deterministic, so re-running the same plan can't place a duplicate (Alpaca
    rejects a repeated client_order_id)."""
    return f"fl-{tag}-{order.ticker}-{order.side}"[:48]
