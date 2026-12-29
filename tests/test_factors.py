import numpy as np
import pandas as pd
import pytest

from factorlab.edgar.submissions import parse_submissions
from factorlab.factors import EngineConfig, ff12, score
from factorlab.factors.engine import normal_scores, sector_neutral_scores
from factorlab.factors.signals import (
    cash_return_on_capital,
    downside_deviation,
    earnings_event_date,
    earnings_yield,
    event_abnormal_return,
    momentum_12_1,
)


# --- sectors -----------------------------------------------------------------

@pytest.mark.parametrize(
    "sic,expected",
    [(3674, "BusEq"), (7372, "BusEq"), (2834, "Hlth"), (6021, "Money"), (1311, "Enrgy"),
     (3711, "Durbl"), (5331, "Shops"), (4911, "Utils"), (4813, "Telcm"), (2080, "NoDur"),
     (3714, "Durbl"), (1000, "Other"), (None, None)],
)
def test_ff12(sic, expected):
    assert ff12(sic) == expected


# --- fundamental signals ----------------------------------------------------

def test_earnings_yield():
    assert earnings_yield(5.0, 100.0) == 0.05
    assert earnings_yield(-5.0, 100.0) == -0.05
    assert earnings_yield(None, 100.0) is None
    assert earnings_yield(5.0, 0) is None


def test_cash_return_on_capital():
    assert cash_return_on_capital(30, 10, 150, 50) == pytest.approx(0.2)
    assert cash_return_on_capital(30, None, 150, 50) == pytest.approx(0.3)
    assert cash_return_on_capital(30, 10, 50, 60) is None


# --- price signals -----------------------------------------------------------

def series(values, start="2020-01-01", freq="B"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


def test_momentum_skips_last_month():
    px = series(np.r_[np.full(232, 100.0), np.full(21, 200.0)])  # 253 days
    # the jump to 200 happens inside the skipped month -> momentum excludes it
    assert momentum_12_1(px, px.index[-1]) == pytest.approx(0.0)
    px2 = series(np.r_[np.full(200, 100.0), np.full(53, 150.0)])
    assert momentum_12_1(px2, px2.index[-1]) == pytest.approx(0.5)
    assert momentum_12_1(px.iloc[:100], px.index[99]) is None


def test_downside_deviation():
    # month-end prices alternating +10% / -10% for 30 months
    levels = [100.0]
    for i in range(30):
        levels.append(levels[-1] * (1.1 if i % 2 == 0 else 0.9))
    px = series(levels, start="2020-01-31", freq="ME")
    dd = downside_deviation(px, px.index[-1])
    # half the months are -10%: sqrt(mean([0.01, 0])) * sqrt(12)
    assert dd == pytest.approx(np.sqrt(0.005) * np.sqrt(12))
    rising = series([100 * 1.01**i for i in range(30)], start="2020-01-31", freq="ME")
    assert downside_deviation(rising, rising.index[-1]) == 0.0
    assert downside_deviation(px.iloc[:10], px.index[9]) is None


# --- earnings surprise -------------------------------------------------------

def filings(rows):
    df = pd.DataFrame(rows, columns=["form", "filing_date", "acceptance", "items"])
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    df["acceptance"] = pd.to_datetime(df["acceptance"]).dt.tz_localize("America/New_York")
    return df


TRADING = pd.bdate_range("2024-04-01", "2024-06-28")


def test_event_after_close_moves_to_next_day():
    f = filings([
        ("8-K", "2024-05-02", "2024-05-02 16:31", "2.02,9.01"),
        ("10-Q", "2024-05-03", "2024-05-03 06:05", ""),
        ("8-K", "2024-05-20", "2024-05-20 08:00", "5.07"),  # not earnings
    ])
    assert earnings_event_date(f, pd.Timestamp("2024-06-01"), TRADING) == pd.Timestamp("2024-05-03")


def test_event_before_close_same_day():
    f = filings([("8-K", "2024-05-02", "2024-05-02 07:00", "2.02")])
    assert earnings_event_date(f, pd.Timestamp("2024-06-01"), TRADING) == pd.Timestamp("2024-05-02")


def test_event_falls_back_to_10q_and_respects_age():
    f = filings([("10-Q", "2024-05-03", "2024-05-03 06:05", "")])
    assert earnings_event_date(f, pd.Timestamp("2024-06-01"), TRADING) == pd.Timestamp("2024-05-03")
    assert earnings_event_date(f, pd.Timestamp("2024-09-30"), TRADING) is None
    assert earnings_event_date(f, pd.Timestamp("2024-05-02"), TRADING) is None  # not filed yet


def test_event_abnormal_return():
    idx = pd.bdate_range("2024-05-01", periods=5)
    stock = pd.Series([100, 100, 110, 121, 121], index=idx, dtype=float)
    market = pd.Series([1.0, 1.0, 1.01, 1.02, 1.02], index=idx)
    # event day idx[2]: window close idx[1] -> close idx[3]
    assert event_abnormal_return(stock, market, idx[2], idx[4]) == pytest.approx(0.21 - 0.02)
    assert event_abnormal_return(stock, market, idx[2], idx[2]) is None  # window incomplete


def test_parse_submissions_keeps_eastern_time():
    payload = {
        "cik": "320193", "sic": "3571",
        "filings": {"recent": {
            "form": ["8-K", "4", "10-Q"],
            "filingDate": ["2024-05-02", "2024-05-02", "2024-05-03"],
            "acceptanceDateTime": ["2024-05-02T16:31:05.000Z", "x", "2024-05-03T06:05:00.000Z"],
            "items": ["2.02,9.01", "", ""],
        }},
    }
    df = parse_submissions(payload)
    assert df["form"].tolist() == ["8-K", "10-Q"]
    assert df["sic"].iloc[0] == 3571
    assert df["acceptance"].iloc[0].hour == 16
    assert str(df["acceptance"].iloc[0].tz) == "America/New_York"


# --- scoring -----------------------------------------------------------------

def test_normal_scores_symmetric_and_nan_safe():
    z = normal_scores(pd.Series([1.0, 2.0, np.nan, 3.0]))
    assert z.iloc[1] == pytest.approx(0.0)
    assert z.iloc[0] == pytest.approx(-z.iloc[3])
    assert np.isnan(z.iloc[2])


def test_sector_neutral_ranks_within_sector():
    raw = pd.Series([1, 2, 3, 4, 5, 100, 200, 300, 400, 500], dtype=float)
    sectors = pd.Series(["A"] * 5 + ["B"] * 5)
    z = sector_neutral_scores(raw, sectors, min_sector_size=5)
    # best in each sector gets the same score regardless of raw level
    assert z.iloc[4] == pytest.approx(z.iloc[9])
    assert z.iloc[0] == pytest.approx(z.iloc[5])


def test_small_sectors_are_pooled():
    raw = pd.Series([1, 2, 3, 4, 5, 6, 7], dtype=float)
    sectors = pd.Series(["A"] * 5 + ["B", "C"])
    z = sector_neutral_scores(raw, sectors, min_sector_size=5)
    assert z.iloc[6] > z.iloc[5]  # B and C pooled and ranked against each other


def raw_frame(n=10, sector="BusEq"):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "ticker": [f"T{i}" for i in range(n)],
        "sector": [sector] * n,
        "value": rng.normal(size=n),
        "cash_quality": rng.normal(size=n),
        "surprise": rng.normal(size=n),
        "low_downside": rng.normal(size=n),
        "momentum": rng.normal(size=n),
    })
    return df


def test_composite_renormalises_missing_signals():
    df = raw_frame()
    df.loc[0, ["surprise", "cash_quality"]] = np.nan  # 3 of 5 left
    df.loc[1, ["surprise", "cash_quality", "value"]] = np.nan  # 2 of 5 left
    out = score(df, EngineConfig()).set_index("ticker")
    assert out.loc["T0", "n_signals"] == 3 and not np.isnan(out.loc["T0", "composite"])
    assert np.isnan(out.loc["T1", "composite"])
    # T0's composite = weighted mean over its 3 available signals
    w = {"value": 0.2, "low_downside": 0.15, "momentum": 0.3}
    expected = sum(out.loc["T0", f"z_{k}"] * v for k, v in w.items()) / sum(w.values())
    assert out.loc["T0", "composite"] == pytest.approx(expected)


def test_cash_quality_excluded_for_financials():
    df = raw_frame(sector="Money")
    out = score(df, EngineConfig())
    assert out["z_cash_quality"].isna().all()
    assert out["composite"].notna().all()


def test_ranking_order():
    df = raw_frame()
    out = score(df, EngineConfig())
    assert out["composite_rank"].tolist() == list(range(1, 11))
    assert out["composite"].is_monotonic_decreasing


# --- turnover variants E (surprise decay) and F (score smoothing) -----------------

def test_surprise_decay_is_linear_and_neutral_without_date():
    from factorlab.factors.engine import surprise_decay
    known = pd.Timestamp("2024-06-30")
    events = pd.Series(pd.to_datetime(["2024-06-30", "2024-05-11", "2024-03-22", "2024-01-01", None]))
    w = surprise_decay(events, known, 100)
    assert w.tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0, 1.0])


def test_variant_e_scales_only_the_surprise_score():
    df = raw_frame()
    as_of = pd.Timestamp("2024-07-01")  # known as of 2024-06-30 with 1-day lag
    df["earnings_event"] = pd.Timestamp("2024-05-11")  # 50 days old -> half weight
    base = score(df, EngineConfig(), as_of).set_index("ticker")
    decayed = score(df, EngineConfig(surprise_decay_days=100), as_of).set_index("ticker")
    assert decayed["z_surprise"].to_numpy() == pytest.approx(0.5 * base.loc[decayed.index, "z_surprise"].to_numpy())
    assert decayed["z_momentum"].to_numpy() == pytest.approx(base.loc[decayed.index, "z_momentum"].to_numpy())


def test_variant_e_needs_as_of():
    df = raw_frame()
    df["earnings_event"] = pd.Timestamp("2024-05-11")
    with pytest.raises(ValueError):
        score(df, EngineConfig(surprise_decay_days=100))


def test_variant_f_averages_available_scores():
    from factorlab.factors import smooth_scores
    cfg = EngineConfig(smooth_months=3)
    cols = ["z_value", "z_cash_quality", "z_surprise", "z_low_downside", "z_momentum"]

    def frame(tickers, val):
        f = pd.DataFrame({"ticker": tickers})
        for c in cols:
            f[c] = val
        return f

    cur = frame(["A", "B"], 1.0)
    prev1 = frame(["A"], -1.0)
    prev1.loc[0, "z_surprise"] = np.nan  # missing that month: ignored, not zero
    prev2 = frame(["A", "B"], 0.0)
    older = frame(["A", "B"], 100.0)  # 4th month back: outside the window
    out = smooth_scores(cur, [prev1, prev2, older], cfg).set_index("ticker")
    assert out.loc["A", "z_value"] == pytest.approx(0.0)  # (1 - 1 + 0) / 3
    assert out.loc["A", "z_surprise"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert out.loc["B", "z_value"] == pytest.approx(0.5)  # B absent last month
    assert set(out.index) == {"A", "B"} and out["composite_rank"].tolist() == [1, 2]


def test_variant_f_off_returns_current_unchanged():
    from factorlab.factors import smooth_scores
    cur = score(raw_frame(), EngineConfig())
    assert smooth_scores(cur, [cur], EngineConfig()) is cur


def test_cache_key_unchanged_while_variants_off():
    from factorlab.backtest.targets import config_key
    from factorlab.portfolio import ConstructionConfig
    u = {"top_n": 1000, "min_median_dollar_volume": 10e6}
    base = config_key(EngineConfig(), ConstructionConfig(), u)
    assert base == "ed91f333e78c"  # the 2026-12-21 buffered cache
    assert config_key(EngineConfig(smooth_months=3), ConstructionConfig(), u) != base
    assert config_key(EngineConfig(surprise_decay_days=100), ConstructionConfig(), u) != base
