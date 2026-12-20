import pandas as pd
import pytest

from factorlab.edgar.facts import FACT_COLUMNS
from factorlab.fundamentals import PitValue
from factorlab.prices.alpaca_bars import bars_to_frame, merge_adjustments, to_alpaca_symbol
from factorlab.universe import market_cap, rank_universe, shares_for_market_cap
from factorlab.universe.ranking import median_dollar_volume

DEI_SHARES = ("dei", "EntityCommonStockSharesOutstanding")
GAAP_SHARES = ("us-gaap", "CommonStockSharesOutstanding")
DILUTED_AVG = ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding")


def fact(tag, start, end, val, filed):
    return {
        "cik": 1, "taxonomy": tag[0], "concept": tag[1], "unit": "shares",
        "start": pd.Timestamp(start) if start else pd.NaT, "end": pd.Timestamp(end),
        "val": val, "fy": None, "fp": None, "form": "10-Q", "filed": pd.Timestamp(filed),
        "accn": "a",
    }


def frame(rows):
    return pd.DataFrame(rows, columns=FACT_COLUMNS)


def price_frame(dates, close, close_split=None, volume=1_000_000):
    idx = pd.to_datetime(dates)
    close = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame(
        {
            "close": close,
            "close_split": close if close_split is None else pd.Series(close_split, index=idx),
            "volume": volume,
        }
    )


# --- share counts ---------------------------------------------------------

def test_shares_prefers_most_recent_instant():
    df = frame([
        fact(GAAP_SHARES, None, "2024-03-31", 100, "2024-05-01"),
        fact(DEI_SHARES, None, "2024-04-20", 98, "2024-05-01"),
        fact(DILUTED_AVG, "2024-01-01", "2024-03-31", 105, "2024-05-01"),
    ])
    v = shares_for_market_cap(df, "2024-05-15")
    assert v.value == 98 and v.tag == "dei:EntityCommonStockSharesOutstanding"


def test_shares_falls_back_to_gaap_total_for_multiclass():
    # Alphabet-style: no undimensioned dei cover figure
    df = frame([fact(GAAP_SHARES, None, "2024-03-31", 12_300, "2024-04-25")])
    assert shares_for_market_cap(df, "2024-05-01").value == 12_300


def test_shares_falls_back_to_diluted_quarter_average():
    # Meta-style: only weighted-average diluted shares; quarter beats YTD
    df = frame([
        fact(DILUTED_AVG, "2024-01-01", "2024-06-30", 2_560, "2024-08-01"),
        fact(DILUTED_AVG, "2024-04-01", "2024-06-30", 2_570, "2024-08-01"),
    ])
    v = shares_for_market_cap(df, "2024-08-15")
    assert v.value == 2_570 and v.method == "latest_period"


def test_stale_share_count_ignored():
    # Berkshire-style: cover figure stopped years ago
    df = frame([fact(DEI_SHARES, None, "2011-04-29", 941_481, "2011-05-06")])
    assert shares_for_market_cap(df, "2024-05-01") is None


# --- market cap -----------------------------------------------------------

def shares_at(end, value=1_000):
    return PitValue(value, pd.Timestamp(end), pd.Timestamp(end), "t", "instant")


def test_market_cap_without_split():
    prices = price_frame(["2024-05-01", "2024-05-02"], [50, 51])
    mc, date = market_cap(prices, shares_at("2024-04-30"), "2024-05-03")
    assert mc == 51 * 1_000 and date == pd.Timestamp("2024-05-02")


def test_market_cap_adjusts_for_split_after_share_date():
    # 4:1 split on 2024-06-10. Split-adjusted history is in post-split units.
    dates = ["2024-06-06", "2024-06-07", "2024-06-10", "2024-06-11"]
    raw = [400, 404, 101, 102]
    split_adj = [100, 101, 101, 102]
    prices = price_frame(dates, raw, split_adj)
    shares = shares_at("2024-06-07", 1_000)  # reported pre-split
    mc, _ = market_cap(prices, shares, "2024-06-11")
    assert mc == pytest.approx(102 * 4_000)
    # before the split, no adjustment
    mc_before, _ = market_cap(prices, shares, "2024-06-07")
    assert mc_before == pytest.approx(404 * 1_000)


def test_market_cap_none_when_price_stale():
    prices = price_frame(["2024-01-02"], [10])
    assert market_cap(prices, shares_at("2023-12-31"), "2024-03-01") is None


# --- liquidity and ranking ------------------------------------------------

def test_median_dollar_volume_requires_history():
    dates = pd.bdate_range("2024-01-01", periods=30)
    prices = price_frame(dates, [10.0] * 30, volume=100)
    assert median_dollar_volume(prices, dates[-1], window=60) is None
    assert median_dollar_volume(prices, dates[-1], window=30) == 1_000


def test_rank_universe_picks_liquid_class_and_screens():
    dates = pd.bdate_range("2024-01-01", periods=70)
    as_of = dates[-1]
    prices = {
        "BIG": price_frame(dates, [100.0] * 70, volume=1_000_000),     # $100M/day
        "BIGB": price_frame(dates, [100.0] * 70, volume=10_000),       # other class
        "SMALL": price_frame(dates, [10.0] * 70, volume=2_000_000),    # $20M/day
        "ILLIQ": price_frame(dates, [500.0] * 70, volume=100),         # $50k/day
    }
    tickers = pd.DataFrame({
        "cik": [1, 1, 2, 3],
        "ticker": ["BIG", "BIGB", "SMALL", "ILLIQ"],
        "name": ["Big", "Big", "Small", "Illiquid"],
        "exchange": ["NYSE"] * 4,
    })
    share_counts = {1: 5_000_000, 2: 1_000_000, 3: 99_000_000}

    def load_facts(cik):
        return frame([fact(DEI_SHARES, None, "2024-02-15", share_counts[cik], "2024-02-20")])

    df = rank_universe(tickers, load_facts, prices, as_of, top_n=10,
                       min_median_dollar_volume=10e6)
    assert df["ticker"].tolist() == ["BIG", "SMALL"]
    assert df.loc[0, "market_cap"] == 100 * 5_000_000
    assert df["rank"].tolist() == [1, 2]


def test_rank_universe_respects_filing_lag():
    dates = pd.bdate_range("2024-01-01", periods=70)
    as_of = dates[-1]
    prices = {"X": price_frame(dates, [10.0] * 70, volume=5_000_000)}
    tickers = pd.DataFrame({"cik": [1], "ticker": ["X"], "name": ["X"], "exchange": ["NYSE"]})

    def load_facts(cik):  # only filing is on as_of itself
        return frame([fact(DEI_SHARES, None, "2024-03-01", 1_000, as_of)])

    assert rank_universe(tickers, load_facts, prices, as_of).empty


# --- Alpaca bar conversion --------------------------------------------------

def test_bars_to_frame_and_merge():
    idx = pd.MultiIndex.from_tuples(
        [("BRK.B", pd.Timestamp("2024-06-03 04:00", tz="UTC")),
         ("BRK.B", pd.Timestamp("2024-06-04 04:00", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    raw = pd.DataFrame({"open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [400.0, 404.0],
                        "volume": [10, 20], "trade_count": [1, 1], "vwap": [1, 2]}, index=idx)
    r = bars_to_frame(raw)
    assert r["ticker"].tolist() == ["BRK-B", "BRK-B"]
    assert r["date"].tolist() == [pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04")]

    split = bars_to_frame(raw.assign(close=[100.0, 101.0]))
    adj = bars_to_frame(raw.assign(close=[99.0, 100.0]))
    m = merge_adjustments(r, split, adj)
    assert m[["close", "close_split", "close_adj"]].iloc[1].tolist() == [404.0, 101.0, 100.0]
    assert to_alpaca_symbol("brk-b") == "BRK.B"
