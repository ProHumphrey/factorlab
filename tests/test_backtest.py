import math

import numpy as np
import pandas as pd
import pytest

from factorlab.backtest import CostModel, HoldoutError, Registry, Target, simulate
from factorlab.backtest.french import parse_monthly_csv
from factorlab.backtest.metrics import (
    deflated_sharpe,
    expected_max_sharpe,
    factor_alpha,
    max_drawdown,
    newey_west_ols,
    probabilistic_sharpe,
    summary,
)
from factorlab.backtest.schedule import execution_date, signal_dates

DAYS = pd.bdate_range("2020-01-01", "2020-03-31")


# --- schedule ------------------------------------------------------------------

def test_signal_dates_month_ends_and_execution():
    sd = signal_dates(DAYS, "2020-01-01", "2020-03-31")
    assert list(sd) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28"), pd.Timestamp("2020-03-31")]
    assert execution_date(DAYS, sd[0]) == pd.Timestamp("2020-02-03")
    assert execution_date(DAYS, sd[-1]) is None


def test_unfinished_month_dropped_and_annual():
    days = pd.bdate_range("2019-01-01", "2020-03-18")
    sd = signal_dates(days, "2019-01-01", "2020-03-18")
    assert sd[-1] == pd.Timestamp("2020-02-28")
    assert list(signal_dates(days, "2019-01-01", "2020-03-18", "annual")) == [pd.Timestamp("2019-12-31")]


# --- costs -----------------------------------------------------------------------

def test_cost_model():
    m = CostModel(half_spread_bps=5, impact_coef=1.0, aum=1e6)
    trades = pd.Series({"A": 0.10, "B": -0.10, "C": 0.05})
    adv = pd.Series({"A": 1e6, "B": 1e8})
    sigma = pd.Series({"A": 0.02, "B": 0.02})
    c = m.cost(trades, adv, sigma)
    # A: 0.1 * (5bps + 0.02*sqrt(0.1)) ; B: 0.1 * (5bps + 0.02*sqrt(0.001)) ; C unknown -> 100bps
    assert c["A"] == pytest.approx(0.1 * (0.0005 + 0.02 * math.sqrt(0.1)))
    assert c["B"] == pytest.approx(0.1 * (0.0005 + 0.02 * math.sqrt(0.001)))
    assert c["C"] == pytest.approx(0.05 * 0.01)


# --- simulation -------------------------------------------------------------------

def test_simulation_drift_and_rebalance():
    idx = pd.bdate_range("2020-01-06", periods=4)
    rets = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    targets = [
        Target(idx[0], idx[0], pd.Series({"A": 0.5, "B": 0.5})),
        Target(idx[1], idx[2], pd.Series({"A": 0.5, "B": 0.5})),
    ]
    res = simulate(targets, rets)
    d = res.daily
    assert d.loc[idx[1], "ret_gross"] == pytest.approx(0.05)
    # after +10% on A: weights 0.55/1.05 and 0.5/1.05 -> rebalance turnover
    wa = 0.55 / 1.05
    assert d.loc[idx[2], "turnover"] == pytest.approx(abs(wa - 0.5))
    assert d.loc[idx[0], "turnover"] == pytest.approx(0.5)  # initial buy (half of |trade|)
    assert res.nav["ret_gross"].iloc[-1] == pytest.approx(1.05)


def test_costs_reduce_net_only():
    idx = pd.bdate_range("2020-01-06", periods=3)
    rets = pd.DataFrame({"A": [0.0, 0.01, 0.01]}, index=idx)
    t = [Target(idx[0], idx[0], pd.Series({"A": 1.0}))]
    adv = pd.DataFrame({"A": [1e9] * 3}, index=idx)
    sigma = pd.DataFrame({"A": [0.01] * 3}, index=idx)
    res = simulate(t, rets, adv, sigma, CostModel(aum=1e6))
    d = res.daily
    expected_cost = 1.0 * (0.0005 + 0.01 * math.sqrt(1e6 / 1e9))
    assert d.loc[idx[0], "cost"] == pytest.approx(expected_cost)
    assert d.loc[idx[0], "ret_net"] == pytest.approx(-expected_cost)
    assert d["ret_gross"].sum() == pytest.approx(0.02)


def test_cash_and_missing_returns():
    idx = pd.bdate_range("2020-01-06", periods=3)
    rets = pd.DataFrame({"A": [0.0, np.nan, 0.02]}, index=idx)
    res = simulate([Target(idx[0], idx[0], pd.Series({"A": 0.5}))], rets)
    d = res.daily
    assert d.loc[idx[0], "cash"] == pytest.approx(0.5)
    assert d.loc[idx[1], "missing_returns"] == 1
    assert d.loc[idx[2], "ret_gross"] == pytest.approx(0.01)


def test_sold_names_leave_portfolio():
    idx = pd.bdate_range("2020-01-06", periods=3)
    rets = pd.DataFrame({"A": [0.0, 0.0, 0.5], "B": [0.0, 0.0, 0.0]}, index=idx)
    t = [Target(idx[0], idx[0], pd.Series({"A": 1.0})), Target(idx[0], idx[1], pd.Series({"B": 1.0}))]
    res = simulate(t, rets)
    assert res.daily.loc[idx[2], "ret_gross"] == 0.0
    assert res.daily.loc[idx[1], "turnover"] == pytest.approx(1.0)


# --- metrics -------------------------------------------------------------------------

def test_summary_basics():
    idx = pd.bdate_range("2020-01-01", periods=252)
    r = pd.Series(0.0004, index=idx)
    r.iloc[100] = -0.05
    s = summary(r)
    assert s["years"] == pytest.approx(1.0)
    assert s["max_drawdown"] == pytest.approx(-0.05)
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)


def test_newey_west_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    y = pd.Series(0.5 + 1.5 * X["f1"] - 0.7 * X["f2"] + rng.normal(scale=0.5, size=n))
    reg = newey_west_ols(y, X)
    assert reg.params["alpha"] == pytest.approx(0.5, abs=0.06)
    assert reg.params["f1"] == pytest.approx(1.5, abs=0.06)
    assert reg.tstats["f1"] > 30
    # with zero lags, NW equals White's heteroskedasticity-robust errors
    assert newey_west_ols(y, X, lags=0).lags == 0


def test_factor_alpha_uses_excess_returns():
    idx = pd.date_range("2010-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(1)
    ff = pd.DataFrame({"Mkt-RF": rng.normal(0.006, 0.04, 120), "RF": 0.002}, index=idx)
    r = 0.002 + 0.001 + 1.0 * ff["Mkt-RF"] + rng.normal(0, 0.001, 120)
    reg = factor_alpha(r, ff)
    assert reg.params["alpha"] == pytest.approx(0.001, abs=0.0005)
    assert reg.params["Mkt-RF"] == pytest.approx(1.0, abs=0.02)


def test_deflated_sharpe_penalises_more_trials():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.01, 0.04, 120))
    psr = probabilistic_sharpe(r)
    assert 0.5 < psr < 1.0
    few = deflated_sharpe(r, [0.1, 0.15, 0.2])
    many = deflated_sharpe(r, list(rng.normal(0.1, 0.1, 100)))
    assert many < few <= psr
    assert expected_max_sharpe(1, 0.01) == 0.0


# --- Ken French parser --------------------------------------------------------------

FRENCH_SAMPLE = """This file was created by CMPT_ME_BEME_RETS using the 202410 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
196307,  -0.39,  -0.41,  -0.97,   0.68,  -1.18,   0.27
196308,   5.07,  -0.80,   1.80,   0.36,  -0.35,   0.25

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
1964,  10.0,  1.0,  1.0,  1.0,  1.0,  3.0
"""


def test_parse_french_monthly_only():
    df = parse_monthly_csv(FRENCH_SAMPLE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("1963-07-31")
    assert df.loc["1963-08-31", "Mkt-RF"] == pytest.approx(0.0507)


# --- registry / holdout -------------------------------------------------------------

def test_holdout_requires_final_and_runs_once(tmp_path):
    reg = Registry(tmp_path)
    reg.check(pd.Timestamp("2014-12-31"), final=False)  # development: fine
    with pytest.raises(HoldoutError, match="inside the holdout"):
        reg.check(pd.Timestamp("2020-12-31"), final=False)
    reg.check(pd.Timestamp("2020-12-31"), final=True)
    monthly = pd.Series([0.01, -0.005, 0.02])
    reg.record("final", {"x": 1}, pd.Timestamp("2015-01-01"), pd.Timestamp("2020-12-31"), monthly, final=True)
    with pytest.raises(HoldoutError, match="already run"):
        reg.check(pd.Timestamp("2020-12-31"), final=True)
    reg.check(pd.Timestamp("2020-12-31"), final=True, force=True)


def test_trials_are_logged(tmp_path):
    reg = Registry(tmp_path)
    for i in range(3):
        reg.record(f"v{i}", {"i": i}, pd.Timestamp("2005-01-01"), pd.Timestamp("2014-12-31"),
                   pd.Series([0.01, 0.02, -0.01, 0.005 * i]))
    assert len(reg.trial_sharpes()) == 3
    assert not reg.lock_path.exists()


def test_build_targets_feeds_variant_f_history_across_resume(tmp_path, monkeypatch):
    """Month k scores every name k; with smooth_months=3 the portfolio must see the
    mean of the last three months, also after resuming from the cache."""
    from types import SimpleNamespace

    import factorlab.backtest.targets as tg
    from factorlab.factors import EngineConfig
    from factorlab.factors.engine import SIGNALS

    dates = pd.DatetimeIndex(pd.date_range("2020-01-31", periods=4, freq="ME"))
    month = {d: k for k, d in enumerate(dates, 1)}
    seen = {}

    class Source:
        def universe(self, prices, d, **kw):
            return pd.DataFrame({"ticker": ["A", "B", "C"], "market_cap": [3.0, 2.0, 1.0]})

    def fake_factors(uni, source, prices, d, engine):
        f = pd.DataFrame({"ticker": uni["ticker"]})
        for s in SIGNALS:
            f[f"z_{s}"] = float(month[d])
        return f

    def fake_portfolio(fac, prices, d, construction, incumbents=()):
        seen[d] = fac.set_index("ticker")["z_value"].mean()
        return SimpleNamespace(weights=pd.Series(1 / 3, index=["A", "B", "C"]))

    monkeypatch.setattr(tg, "compute_factors", fake_factors)
    monkeypatch.setattr(tg, "construct_portfolio", fake_portfolio)
    engine = EngineConfig(smooth_months=3)
    tg.build_targets(dates[:3], Source(), {}, tmp_path, engine, progress=lambda m: None)
    tg.build_targets(dates, Source(), {}, tmp_path, engine, progress=lambda m: None)  # resume
    assert [seen[d] for d in dates] == pytest.approx([1.0, 1.5, 2.0, 3.0])


def test_recost_matches_a_fresh_simulation():
    from factorlab.backtest.costs import recost
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-06", periods=30)
    rets = pd.DataFrame(rng.normal(0, 0.02, (30, 3)), index=idx, columns=list("ABC"))
    adv = pd.DataFrame(1e8, index=idx, columns=list("ABC"))
    sigma = pd.DataFrame(0.02, index=idx, columns=list("ABC"))
    t = [Target(idx[0], idx[0], pd.Series({"A": 0.5, "B": 0.5})),
         Target(idx[9], idx[10], pd.Series({"B": 0.3, "C": 0.7}))]
    base = simulate(t, rets, adv, sigma, CostModel(half_spread_bps=5)).daily
    fresh = simulate(t, rets, adv, sigma, CostModel(half_spread_bps=20)).daily
    assert recost(base, 20, 5).to_numpy() == pytest.approx(fresh["ret_net"].to_numpy(), abs=1e-12)
    assert recost(base, 5, 5).to_numpy() == pytest.approx(base["ret_net"].to_numpy(), abs=1e-12)


def test_targets_from_another_start_or_frequency_are_never_reused(tmp_path, monkeypatch):
    """A short run must not leave portfolios (built from an empty book) for a longer one."""
    from types import SimpleNamespace

    import factorlab.backtest.targets as tg

    dates = pd.date_range("2002-11-30", periods=26, freq="ME")
    seen, scored = [], []

    class Source:
        def universe(self, prices, d, **kw):
            return pd.DataFrame({"ticker": ["A"], "market_cap": [1.0]})

    def fake_factors(uni, source, prices, d, engine):
        scored.append(d)
        return pd.DataFrame({"ticker": ["A"], "z_value": [0.0]})

    def fake_portfolio(fac, prices, d, construction, incumbents=()):
        seen.append((d, list(incumbents)))
        return SimpleNamespace(weights=pd.Series({"A": 1.0}))

    monkeypatch.setattr(tg, "compute_factors", fake_factors)
    monkeypatch.setattr(tg, "construct_portfolio", fake_portfolio)
    run = lambda ds: tg.build_targets(ds, Source(), {}, tmp_path, progress=lambda m: None)  # noqa: E731
    run(dates[2:5])                       # short run from January 2003
    seen.clear()
    run(dates)
    assert len(seen) == 26 and all(held == ["A"] for _, held in seen[1:])
    assert len(scored) == 26              # scores are shared, so none computed twice
    seen.clear()
    run(dates[[1, 13, 25]])               # annual run on the same settings
    assert len(seen) == 3
    seen.clear()
    run(dates)
    assert not seen                       # an identical run is fully cached
    next(tmp_path.glob("*/from_2002-11-30_monthly/2004-10-31.parquet")).unlink()
    run(dates)
    assert [d for d, _ in seen] == list(dates[23:])   # a gap rebuilds what follows
