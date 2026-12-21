import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio import ConstructionConfig, cap_weights, construct_portfolio
from factorlab.portfolio.construction import select_holdings
from factorlab.portfolio.correlation import correlation_matrix, down_months, monthly_returns
from factorlab.universe.ranking import median_dollar_volume

AS_OF = pd.Timestamp("2024-12-31")


def daily_prices(monthly_rets: np.ndarray, volume: float = 1e6) -> pd.DataFrame:
    """Daily frame whose month-end closes follow the given monthly returns."""
    month_ends = pd.date_range(end=AS_OF, periods=len(monthly_rets) + 1, freq="ME")
    levels = 100 * np.cumprod(np.r_[1.0, 1 + monthly_rets])
    monthly = pd.Series(levels, index=month_ends)
    days = pd.bdate_range(month_ends[0] - pd.offsets.MonthBegin(1), AS_OF)
    close = monthly.reindex(days.union(month_ends)).bfill().reindex(days).ffill()
    return pd.DataFrame({"close": close, "close_split": close, "close_adj": close, "volume": volume})


@pytest.fixture
def market():
    rng = np.random.default_rng(42)
    m = rng.normal(0.01, 0.05, 36)
    noise = lambda s: rng.normal(0, s, 36)  # noqa: E731
    rets = {
        "AAA": m + noise(0.01),        # rank 1
        "AAB": m + noise(0.01),        # near-duplicate of AAA -> skipped
        "IND1": noise(0.05),           # independent
        "IND2": noise(0.05),
        "IND3": noise(0.05),
    }
    return {t: daily_prices(r) for t, r in rets.items()}


def factors_for(tickers):
    return pd.DataFrame({
        "ticker": tickers,
        "composite": np.linspace(1, 0, len(tickers)),
        "composite_rank": range(1, len(tickers) + 1),
        "sector": ["BusEq"] * len(tickers),
    })


def test_monthly_returns_shape(market):
    rets = monthly_returns(market, list(market), AS_OF, months=36)
    assert rets.shape == (36, 5)
    assert rets.index[-1] == AS_OF


def test_near_duplicate_skipped(market):
    pf = construct_portfolio(
        factors_for(["AAA", "AAB", "IND1", "IND2", "IND3"]), market, AS_OF,
        ConstructionConfig(n_holdings=4),
    )
    assert list(pf.weights.index) == ["AAA", "IND1", "IND2", "IND3"]
    row = pf.decisions.set_index("ticker").loc["AAB"]
    assert row["decision"] == "skipped" and "AAA" in row["reason"]
    assert pf.weights.sum() == pytest.approx(1.0) and pf.cash == 0
    assert pf.avg_pair_corr < pf.naive_avg_pair_corr


def test_short_history_skipped(market):
    market = dict(market)
    market["NEW"] = daily_prices(np.full(10, 0.01))
    pf = construct_portfolio(
        factors_for(["NEW", "AAA", "IND1"]), market, AS_OF, ConstructionConfig(n_holdings=3)
    )
    assert "NEW" not in pf.weights.index
    assert pf.decisions.set_index("ticker").loc["NEW", "reason"] == "insufficient return history"


def test_average_correlation_rule():
    corr = pd.DataFrame(
        [[1, 0.6, 0.6, 0.0], [0.6, 1, 0.6, 0.0], [0.6, 0.6, 1, 0.0], [0.0, 0.0, 0.0, 1]],
        index=list("ABCD"), columns=list("ABCD"), dtype=float,
    )
    cfg = ConstructionConfig(n_holdings=4, max_pair_corr=0.8, max_avg_corr=0.5)
    selected, log = select_holdings(list("ABCD"), corr, cfg)
    assert selected == ["A", "D"]  # B: avg 0.6 vs {A}; C: avg 0.6 vs {A}
    assert log.set_index("ticker").loc["B", "reason"].startswith("avg corr")


def test_stops_at_n_holdings(market):
    pf = construct_portfolio(
        factors_for(["IND1", "IND2", "IND3", "AAA"]), market, AS_OF, ConstructionConfig(n_holdings=2)
    )
    assert len(pf.weights) == 2 and len(pf.decisions) == 2


def test_cap_weights_water_fill():
    w = pd.Series(0.25, index=list("ABCD"))
    caps = pd.Series({"A": 0.10, "B": 0.40, "C": 0.40, "D": 0.40})
    out, cash = cap_weights(w, caps)
    assert out["A"] == pytest.approx(0.10)
    assert out[["B", "C", "D"]].tolist() == pytest.approx([0.30] * 3)
    assert cash == pytest.approx(0.0)


def test_cap_weights_leaves_cash_when_all_capped():
    w = pd.Series(0.5, index=list("AB"))
    out, cash = cap_weights(w, pd.Series({"A": 0.2, "B": 0.3}))
    assert out.tolist() == pytest.approx([0.2, 0.3]) and cash == pytest.approx(0.5)


def test_aum_capacity_cap(market):
    # at $1B AUM each position is capped at 5% of its 20-day median dollar volume
    tickers = ["AAA", "IND1", "IND2", "IND3"]
    pf = construct_portfolio(
        factors_for(tickers), market, AS_OF, ConstructionConfig(n_holdings=4, aum=1e9)
    )
    caps = {t: 0.05 * median_dollar_volume(market[t], AS_OF, 20) / 1e9 for t in tickers}
    for t in tickers:
        assert pf.weights[t] == pytest.approx(caps[t])  # all far below 25%
    assert pf.cash == pytest.approx(1 - sum(caps.values()))


def test_downside_correlation_uses_down_months_only():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-31", periods=24, freq="ME")
    m = np.tile([1.0, -1.0], 12) * rng.uniform(0.02, 0.10, 24)
    x = m + rng.normal(0, 0.003, 24)
    # Y falls with the market but also falls when it rises: uncorrelated overall,
    # strongly correlated in sell-offs
    y = -np.abs(m) + rng.normal(0, 0.003, 24)
    rets = pd.DataFrame({"M": m, "X": x, "Y": y}, index=idx)
    assert len(down_months(rets)) == 12
    full = correlation_matrix(rets, min_periods=12)
    down = correlation_matrix(rets, downside_only=True, min_down_periods=8)
    assert abs(full.loc["X", "Y"]) < 0.3
    assert down.loc["X", "Y"] > 0.8


def _independent_corr(names):
    return pd.DataFrame(np.eye(len(names)), index=names, columns=names)


def test_buffer_keeps_incumbent_within_hold_rank():
    names = list("ABCDEF")
    cfg = ConstructionConfig(n_holdings=3, hold_rank=5)
    # E was held and is ranked 5th: kept, displacing C (3rd)
    selected, log = select_holdings(names, _independent_corr(names), cfg, incumbents=["E"])
    assert selected == ["E", "A", "B"]
    assert log.set_index("ticker").loc["E", "decision"] == "retained"
    assert log["candidate_rank"].is_monotonic_increasing


def test_buffer_drops_incumbent_below_hold_rank():
    names = list("ABCDEF")
    cfg = ConstructionConfig(n_holdings=3, hold_rank=5)
    selected, _ = select_holdings(names, _independent_corr(names), cfg, incumbents=["F"])
    assert selected == ["A", "B", "C"]


def test_buffer_off_matches_plain_ranking():
    names = list("ABCDEF")
    cfg = ConstructionConfig(n_holdings=3, hold_rank=None)
    selected, _ = select_holdings(names, _independent_corr(names), cfg, incumbents=["E"])
    assert selected == ["A", "B", "C"]


def test_buffered_incumbent_still_faces_correlation_screen():
    names = list("ABCD")
    corr = _independent_corr(names)
    corr.loc["C", "D"] = corr.loc["D", "C"] = 0.9
    cfg = ConstructionConfig(n_holdings=2, hold_rank=4)
    selected, log = select_holdings(names, corr, cfg, incumbents=["C", "D"])
    assert selected == ["C", "A"]  # D duplicates C, so it is skipped
    assert log.set_index("ticker").loc["D", "decision"] == "skipped"
