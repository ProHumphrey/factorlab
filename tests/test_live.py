from types import SimpleNamespace

import pandas as pd
import pytest
from alpaca.trading.enums import TimeInForce

from factorlab.live.broker import AccountState, PaperBroker
from factorlab.live.calendar import (
    is_month_end_trading_day,
    latest_signal_date,
    next_trading_day,
    trading_days_late,
)
from factorlab.live.orders import OrderPolicy, SafetyError, client_order_id, plan_orders

DAYS = pd.bdate_range("2026-11-02", "2027-01-29").drop(
    [pd.Timestamp("2026-11-26"), pd.Timestamp("2026-12-25"), pd.Timestamp("2027-01-01")]
)


# --- calendar --------------------------------------------------------------------

def test_month_end_and_signal_dates():
    assert is_month_end_trading_day(pd.Timestamp("2026-11-30"), DAYS)
    assert is_month_end_trading_day(pd.Timestamp("2026-12-31"), DAYS)
    assert not is_month_end_trading_day(pd.Timestamp("2026-12-30"), DAYS)
    assert latest_signal_date(pd.Timestamp("2026-12-20"), DAYS) == pd.Timestamp("2026-11-30")
    assert latest_signal_date(pd.Timestamp("2026-12-31"), DAYS) == pd.Timestamp("2026-12-31")


def test_execution_day_skips_holiday_and_lateness():
    signal = pd.Timestamp("2026-12-31")
    assert next_trading_day(signal, DAYS) == pd.Timestamp("2027-01-04")  # Jan 1 holiday
    assert trading_days_late(signal, pd.Timestamp("2027-01-04"), DAYS) == 0
    assert trading_days_late(signal, pd.Timestamp("2027-01-06"), DAYS) == 2
    assert trading_days_late(signal, pd.Timestamp("2026-12-31"), DAYS) < 0
    assert trading_days_late(signal, pd.Timestamp("2027-01-03"), DAYS) < 0  # Sunday before


# --- order planning ----------------------------------------------------------------

def test_initial_buy_from_cash():
    targets = pd.Series({"AAA": 0.5, "BBB": 0.5})
    orders = plan_orders(targets, pd.Series(dtype=float), pd.Series({"AAA": 100.0, "BBB": 33.0}),
                         equity=100_000, cash=100_000, policy=OrderPolicy(max_order_pct=0.6))
    by = {o.ticker: o for o in orders}
    # 1% cash buffer: 49,500 per name
    assert by["AAA"].qty == 495 and by["AAA"].side == "buy" and by["AAA"].reason == "enter"
    assert by["BBB"].qty == 1500  # floor(49,500 / 33)


def test_exit_trim_and_small_drift_skipped():
    targets = pd.Series({"AAA": 0.10, "CCC": 0.10})
    positions = pd.Series({"AAA": 100.0, "BBB": 50.0, "CCC": 120.0})
    prices = pd.Series({"AAA": 99.5, "BBB": 200.0, "CCC": 100.0})
    orders = plan_orders(targets, positions, prices, equity=100_000, cash=60_000)
    by = {o.ticker: o for o in orders}
    assert "AAA" not in by  # 9,950 held vs 9,900 target: below threshold
    assert by["BBB"].side == "sell" and by["BBB"].qty == 50 and by["BBB"].reason == "exit"
    assert by["CCC"].side == "sell" and by["CCC"].qty == 21 and by["CCC"].reason == "trim"


def test_safety_limits():
    with pytest.raises(SafetyError, match="15%"):
        plan_orders(pd.Series({"AAA": 0.5}), pd.Series(dtype=float), pd.Series({"AAA": 10.0}),
                    equity=100_000, cash=100_000)
    with pytest.raises(SafetyError, match="no price"):
        plan_orders(pd.Series({"AAA": 0.1}), pd.Series(dtype=float), pd.Series(dtype=float),
                    equity=100_000, cash=100_000)
    with pytest.raises(SafetyError, match="short"):
        plan_orders(pd.Series({"AAA": 0.1}), pd.Series({"AAA": -5.0}), pd.Series({"AAA": 10.0}),
                    equity=100_000, cash=100_000)
    with pytest.raises(SafetyError, match="margin"):
        plan_orders(pd.Series({"AAA": 0.1}), pd.Series(dtype=float), pd.Series({"AAA": 10.0}),
                    equity=100_000, cash=1_000)
    with pytest.raises(SafetyError, match="sum to at most 1"):
        plan_orders(pd.Series({"AAA": 0.7, "BBB": 0.7}), pd.Series(dtype=float),
                    pd.Series({"AAA": 1.0, "BBB": 1.0}), equity=100_000, cash=100_000)


def test_client_order_id_is_deterministic():
    o = plan_orders(pd.Series({"BRK-B": 0.1}), pd.Series(dtype=float), pd.Series({"BRK-B": 500.0}),
                    equity=100_000, cash=100_000)[0]
    assert client_order_id("20261231", o) == "fl-20261231-BRK-B-buy"


# --- broker submit path (fake Alpaca client) ----------------------------------------

class FakeTrading:
    def __init__(self, open_orders=()):
        self.submitted = []
        self._open = list(open_orders)

    def get_account(self):
        return SimpleNamespace(equity="100000", cash="100000", status="AccountStatus.ACTIVE",
                               trading_blocked=False, account_blocked=False)

    def get_all_positions(self):
        return []

    def get_orders(self, req):
        return self._open

    def submit_order(self, req):
        self.submitted.append(req)
        return SimpleNamespace(status="accepted", id="x")


def fake_broker(open_orders=()):
    b = object.__new__(PaperBroker)
    b.trading = FakeTrading(open_orders)
    return b


ORDERS = plan_orders(pd.Series({"AAA": 0.1}), pd.Series(dtype=float), pd.Series({"AAA": 50.0}),
                     equity=100_000, cash=100_000)
MORNING = pd.Timestamp("2027-01-04 10:00", tz="America/New_York")


def test_submit_uses_market_on_close():
    b = fake_broker()
    res = b.submit(ORDERS, "20261231", now=MORNING)
    req = b.trading.submitted[0]
    assert req.time_in_force == TimeInForce.CLS and req.symbol == "AAA"
    assert req.client_order_id == "fl-20261231-AAA-buy"
    assert res["status"].tolist() == ["accepted"]


def test_submit_refuses_after_cutoff():
    with pytest.raises(SafetyError, match="too late"):
        fake_broker().submit(ORDERS, "20261231", now=pd.Timestamp("2027-01-04 15:46", tz="America/New_York"))


def test_submit_refuses_with_other_plans_open():
    other = SimpleNamespace(client_order_id="fl-20261130-XYZ-buy")
    with pytest.raises(SafetyError, match="another plan"):
        fake_broker([other]).submit(ORDERS, "20261231", now=MORNING)


def test_account_state_parses_positions():
    b = fake_broker()
    st = b.state()
    assert isinstance(st, AccountState) and st.equity == 100_000 and st.positions.empty
