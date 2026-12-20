import pytest

from factorlab.edgar.facts import parse_company_facts
from factorlab.edgar.universe import lookup_ciks, parse_tickers_exchange

PAYLOAD = {
    "cik": 320193,
    "entityName": "Example Inc.",
    "facts": {
        "us-gaap": {
            "Assets": {
                "units": {
                    "USD": [
                        {"end": "2023-09-30", "val": 352583000000, "fy": 2023, "fp": "FY",
                         "form": "10-K", "filed": "2023-11-03", "accn": "0000320193-23-000106"},
                        {"end": "2023-09-30", "val": 1, "fy": 2023, "fp": "FY",
                         "form": "8-K", "filed": "2023-11-02", "accn": "x"},
                    ]
                }
            },
            "SomethingElse": {
                "units": {"USD": [{"end": "2023-09-30", "val": 7, "form": "10-K",
                                   "filed": "2023-11-03", "accn": "y"}]}
            },
        }
    },
}


def test_parse_filters_tags_and_forms():
    df = parse_company_facts(PAYLOAD, tags={("us-gaap", "Assets")})
    assert len(df) == 1
    row = df.iloc[0]
    assert row["cik"] == 320193 and row["val"] == 352583000000
    assert str(row["filed"].date()) == "2023-11-03"
    assert row["start"] != row["start"]  # NaT for an instant


def test_parse_keeps_everything_without_filters():
    df = parse_company_facts(PAYLOAD, tags=None, forms=None)
    assert len(df) == 3


def test_tickers_exchange():
    payload = {
        "fields": ["cik", "name", "ticker", "exchange"],
        "data": [
            [320193, "Apple Inc.", "AAPL", "Nasdaq"],
            [1, "OTC Co", "OTCX", "OTC"],
            [1067983, "Berkshire", "brk-b", "NYSE"],
        ],
    }
    df = parse_tickers_exchange(payload)
    assert set(df["ticker"]) == {"AAPL", "BRK-B"}
    assert lookup_ciks(df, ["aapl"]) == {"AAPL": 320193}
    with pytest.raises(KeyError, match="OTCX"):
        lookup_ciks(df, ["OTCX"])
