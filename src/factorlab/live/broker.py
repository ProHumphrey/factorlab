"""Thin wrapper around Alpaca's paper trading API.

Refuses to run unless the configuration says paper, and refuses to trade when the
account is blocked or when orders for a different plan are still open. Orders are
market-on-close (TimeInForce.CLS), matching the backtest's execution at the close.
Alpaca rejects CLS orders submitted after 15:50 ET, so trade() stops at 15:45.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetCalendarRequest,
    GetOrdersRequest,
    GetPortfolioHistoryRequest,
    MarketOrderRequest,
)

from ..config import Settings, get_settings
from ..prices.alpaca_bars import from_alpaca_symbol, make_data_client, to_alpaca_symbol
from .orders import PlannedOrder, SafetyError, client_order_id

MARKET_TZ = "America/New_York"
CLS_CUTOFF = (15, 45)
ORDER_PREFIX = "fl-"


@dataclass
class AccountState:
    equity: float
    cash: float
    status: str
    trading_blocked: bool
    positions: pd.Series  # ticker -> shares
    prices: pd.Series  # ticker -> current price (held names)


class PaperBroker:
    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        if not s.alpaca_paper:
            raise SafetyError("ALPACA_PAPER is not true: this project only trades paper accounts")
        if not (s.alpaca_api_key and s.alpaca_secret_key):
            raise SafetyError("Alpaca keys missing from .env")
        self.trading = TradingClient(s.alpaca_api_key, s.alpaca_secret_key, paper=True)
        self.data = make_data_client(s)

    # --- reads -----------------------------------------------------------------
    def trading_days(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
        cal = self.trading.get_calendar(
            GetCalendarRequest(start=pd.Timestamp(start).date(), end=pd.Timestamp(end).date())
        )
        return pd.DatetimeIndex(sorted(pd.Timestamp(c.date) for c in cal))

    def state(self) -> AccountState:
        acct = self.trading.get_account()
        positions = self.trading.get_all_positions()
        qty = pd.Series({from_alpaca_symbol(p.symbol): float(p.qty) for p in positions}, dtype=float)
        px = pd.Series(
            {from_alpaca_symbol(p.symbol): float(p.current_price) for p in positions if p.current_price},
            dtype=float,
        )
        return AccountState(
            equity=float(acct.equity),
            cash=float(acct.cash),
            status=str(acct.status),
            trading_blocked=bool(acct.trading_blocked or acct.account_blocked),
            positions=qty,
            prices=px,
        )

    def latest_prices(self, tickers: list[str]) -> pd.Series:
        """Latest trade per ticker (IEX feed: fine for sizing, free in real time)."""
        if not tickers:
            return pd.Series(dtype=float)
        out = {}
        symbols = [to_alpaca_symbol(t) for t in tickers]
        for i in range(0, len(symbols), 200):
            trades = self.data.get_stock_latest_trade(
                StockLatestTradeRequest(symbol_or_symbols=symbols[i : i + 200], feed=DataFeed.IEX)
            )
            out.update({from_alpaca_symbol(sym): float(tr.price) for sym, tr in trades.items()})
        return pd.Series(out, dtype=float)

    def untradable(self, tickers: list[str]) -> list[str]:
        bad = []
        for t in tickers:
            try:
                asset = self.trading.get_asset(to_alpaca_symbol(t))
                if not asset.tradable:
                    bad.append(t)
            except APIError:
                bad.append(t)
        return bad

    def our_orders(self, status: QueryOrderStatus, after: pd.Timestamp | None = None) -> list:
        req = GetOrdersRequest(status=status, limit=500, after=after, nested=False)
        return [o for o in self.trading.get_orders(req) if (o.client_order_id or "").startswith(ORDER_PREFIX)]

    def equity_history(self, start: pd.Timestamp) -> pd.Series:
        h = self.trading.get_portfolio_history(
            GetPortfolioHistoryRequest(start=pd.Timestamp(start).to_pydatetime(), timeframe="1D")
        )
        idx = pd.to_datetime(h.timestamp, unit="s", utc=True).tz_convert(MARKET_TZ).tz_localize(None).normalize()
        return pd.Series(h.equity, index=idx, name="equity", dtype=float)

    # --- writes ------------------------------------------------------------------
    def submit(self, orders: list[PlannedOrder], tag: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
        now = (now or pd.Timestamp.now(tz=MARKET_TZ)).tz_convert(MARKET_TZ)
        if (now.hour, now.minute) >= CLS_CUTOFF:
            raise SafetyError("too late for market-on-close orders today (cutoff 15:45 ET)")
        state = self.state()
        if state.trading_blocked or "ACTIVE" not in state.status:
            raise SafetyError(f"account not tradable: {state.status}")
        other = [o.client_order_id for o in self.our_orders(QueryOrderStatus.OPEN)
                 if not o.client_order_id.startswith(f"{ORDER_PREFIX}{tag}-")]
        if other:
            raise SafetyError(f"open orders from another plan: {other[:5]}")

        rows = []
        # sells first so their proceeds are visible to the account before buys
        for o in sorted(orders, key=lambda o: o.side != "sell"):
            coid = client_order_id(tag, o)
            try:
                res = self.trading.submit_order(MarketOrderRequest(
                    symbol=to_alpaca_symbol(o.ticker),
                    qty=o.qty,
                    side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                    time_in_force=TimeInForce.CLS,
                    client_order_id=coid,
                ))
                rows.append({"ticker": o.ticker, "client_order_id": coid, "status": str(res.status),
                             "id": str(res.id), "error": ""})
            except APIError as exc:
                dup = "client_order_id" in str(exc).lower()
                rows.append({"ticker": o.ticker, "client_order_id": coid,
                             "status": "already_submitted" if dup else "rejected", "id": "",
                             "error": str(exc)})
        return pd.DataFrame(rows)
