import pandas as pd
import pytest

from factorlab.edgar.facts import FACT_COLUMNS
from factorlab.fundamentals import field_value, instant_value, ttm_value

OCF = ("us-gaap", "NetCashProvidedByUsedInOperatingActivities")
ASSETS = ("us-gaap", "Assets")


def fact(tag, start, end, val, filed, accn="a", unit="USD"):
    return {
        "cik": 1, "taxonomy": tag[0], "concept": tag[1], "unit": unit,
        "start": pd.Timestamp(start) if start else pd.NaT, "end": pd.Timestamp(end),
        "val": val, "fy": None, "fp": None, "form": "10-Q", "filed": pd.Timestamp(filed),
        "accn": accn,
    }


def frame(rows):
    return pd.DataFrame(rows, columns=FACT_COLUMNS)


@pytest.fixture
def ocf():
    """Calendar-year company. 10-Q cash flow is YTD-only, as in real filings."""
    return frame([
        fact(OCF, "2022-01-01", "2022-12-31", 100, "2023-02-15", "k22"),
        # Q1 2023 10-Q: current YTD + prior-year comparative
        fact(OCF, "2023-01-01", "2023-03-31", 30, "2023-05-01", "q1"),
        fact(OCF, "2022-01-01", "2022-03-31", 20, "2023-05-01", "q1"),
        # Q2 2023 10-Q: 6-month YTD, its comparative, and a 3-month figure
        fact(OCF, "2023-01-01", "2023-06-30", 70, "2023-08-01", "q2"),
        fact(OCF, "2022-01-01", "2022-06-30", 45, "2023-08-01", "q2"),
        fact(OCF, "2023-04-01", "2023-06-30", 40, "2023-08-01", "q2"),
    ])


def test_annual_value_after_10k(ocf):
    v = ttm_value(ocf, "2023-03-01")
    assert v.value == 100 and v.method == "annual"


def test_nothing_visible_before_first_filing(ocf):
    assert ttm_value(ocf, "2023-02-14") is None


def test_q1_bridge(ocf):
    v = ttm_value(ocf, "2023-05-15")
    assert v.value == 100 + 30 - 20
    assert v.method == "ytd_bridge"
    assert v.period_end == pd.Timestamp("2023-03-31")


def test_q2_uses_ytd_not_three_month(ocf):
    v = ttm_value(ocf, "2023-08-15")
    assert v.value == 100 + 70 - 45


def test_filing_day_is_visible(ocf):
    assert ttm_value(ocf, "2023-05-01").value == 110
    assert ttm_value(ocf, "2023-04-30").value == 100


def test_restatement_only_visible_after_it_is_filed(ocf):
    restated = pd.concat(
        [ocf, frame([fact(OCF, "2022-01-01", "2022-12-31", 90, "2023-06-01", "k22a")])],
        ignore_index=True,
    )
    assert ttm_value(restated, "2023-05-15").value == 100 + 30 - 20
    assert ttm_value(restated, "2023-08-15").value == 90 + 70 - 45


def test_stale_values_dropped(ocf):
    assert ttm_value(ocf, "2024-06-01") is None  # latest period ended 2023-06-30
    assert ttm_value(ocf, "2024-06-01", max_staleness_days=400).value == 125


def test_missing_comparative_returns_none():
    df = frame([
        fact(OCF, "2022-01-01", "2022-12-31", 100, "2023-02-15"),
        fact(OCF, "2023-01-01", "2023-03-31", 30, "2023-05-01"),
    ])
    assert ttm_value(df, "2023-05-15") is None


def test_instant_latest_visible_period():
    df = frame([
        fact(ASSETS, None, "2022-12-31", 500, "2023-02-15"),
        fact(ASSETS, None, "2023-03-31", 520, "2023-05-01"),
    ])
    assert instant_value(df, "2023-04-15").value == 500
    v = instant_value(df, "2023-05-02")
    assert v.value == 520 and v.method == "instant"


def test_field_bridges_a_tag_switch():
    old = ("us-gaap", "Revenues")
    new = ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax")
    df = frame([
        fact(old, "2022-01-01", "2022-12-31", 1000, "2023-02-15"),
        fact(new, "2023-01-01", "2023-03-31", 300, "2023-05-01"),
        fact(new, "2022-01-01", "2022-03-31", 250, "2023-05-01"),
    ])
    v = field_value(df, "revenue", "2023-05-15")
    assert v.value == 1000 + 300 - 250
    assert v.tag == "us-gaap:" + new[1]


def test_field_prefers_higher_priority_tag_for_same_period():
    old = ("us-gaap", "Revenues")
    new = ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax")
    df = frame([
        fact(old, "2022-01-01", "2022-12-31", 999, "2023-02-15"),
        fact(new, "2022-01-01", "2022-12-31", 1000, "2023-02-15"),
    ])
    assert field_value(df, "revenue", "2023-03-01").value == 1000


def test_field_ignores_other_units():
    df = frame([fact(ASSETS, None, "2022-12-31", 5, "2023-02-15", unit="EUR")])
    assert field_value(df, "total_assets", "2023-03-01") is None
