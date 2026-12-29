"""WRDS adapter on synthetic data shaped like the real tables (no WRDS access needed)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from factorlab.factors import compute_factors
from factorlab.wrds.compustat import CcmLink, CompustatFundamentals, prepare_fundq
from factorlab.wrds import connection, download as download_mod
from factorlab.wrds.connection import WrdsConnection, resolve_table
from factorlab.wrds.crsp import SHUMWAY_DLRET, crsp_universe, price_frames
from factorlab.wrds.download import DATASETS, build_sql, download, read_dataset
from factorlab.wrds.ibes import IbesSurprise, available_date
from factorlab.wrds.schema import TABLES, TableSpec
from factorlab.wrds.source import WrdsData, WrdsSource

T = pd.Timestamp
DAYS = pd.bdate_range("2009-01-01", "2010-12-31")


def daily_rows(permno, days, prc=10.0, vol=1e6, ret=0.001, shrout=1000.0, cfacpr=1.0):
    return pd.DataFrame({"permno": float(permno), "date": days, "prc": prc, "vol": vol,
                         "ret": ret, "shrout": shrout, "cfacpr": cfacpr})


# --- CRSP prices -------------------------------------------------------------

def test_price_frames_basics():
    d = daily_rows(1, DAYS[:5], prc=[-10.0, 10.5, 11.0, 11.0, 12.0], ret=[np.nan, 0.05, 0.0476, 0.0, 0.0909],
                   shrout=2000.0, cfacpr=2.0)
    f = price_frames(d)["1"]
    assert f["close"].iloc[0] == 10.0                     # bid/ask midpoint sign dropped
    assert f["close_split"].iloc[0] == 5.0
    assert f["shares"].iloc[0] == 2_000_000               # shrout is in thousands
    assert f["close_adj"].iloc[0] == 1.0
    assert f["close_adj"].iloc[-1] == pytest.approx(1.05 * 1.0476 * 1.0909)


def test_delisting_return_compounds_on_last_day():
    d = daily_rows(1, DAYS[:3], ret=0.0)
    delist = pd.DataFrame({"permno": [1.0], "dlstdt": [DAYS[2]], "dlstcd": [233], "dlret": [0.10]})
    f = price_frames(d, delist)["1"]
    assert f["close_adj"].iloc[-1] == pytest.approx(1.10)


def test_delisting_after_last_trade_lands_on_next_trading_day_with_shumway_fill():
    other = daily_rows(2, DAYS[:10], ret=0.0)             # defines the trading calendar
    d = daily_rows(1, DAYS[:3], ret=0.0)                  # last trade Mon 2009-01-05
    delist = pd.DataFrame({"permno": [1.0], "dlstdt": [T("2009-01-10")],  # a Saturday
                           "dlstcd": [552], "dlret": [np.nan]})
    f = price_frames(pd.concat([d, other]), delist)["1"]
    assert len(f) == 4 and np.isnan(f["close"].iloc[-1])
    assert f.index[-1] == T("2009-01-12")                 # next trading day
    assert f["close_adj"].iloc[-1] == pytest.approx(1 + SHUMWAY_DLRET)


def test_merger_delisting_without_return_is_not_filled():
    d = daily_rows(1, DAYS[:3], ret=0.0)
    delist = pd.DataFrame({"permno": [1.0], "dlstdt": [DAYS[2]], "dlstcd": [233], "dlret": [np.nan]})
    assert price_frames(d, delist)["1"]["close_adj"].iloc[-1] == pytest.approx(1.0)


# --- CRSP universe -----------------------------------------------------------

def names_row(permno, permco, shrcd=11, exchcd=1, siccd=3570, start="1990-01-01", end=None,
              ticker="X", name="X CO"):
    return {"permno": float(permno), "permco": float(permco), "namedt": T(start),
            "nameendt": T(end) if end else pd.NaT, "shrcd": shrcd, "exchcd": exchcd,
            "siccd": siccd, "ticker": ticker, "comnam": name}


def test_crsp_universe_filters_and_share_classes():
    days = DAYS[:80]
    daily = pd.concat([
        daily_rows(1, days, prc=100, vol=1e6, shrout=1000),     # big, liquid
        daily_rows(2, days, prc=50, vol=1e4, shrout=1000),      # class B of permco 10: illiquid
        daily_rows(3, days, prc=20, vol=1e6, shrout=1000),      # ADR (shrcd 31)
        daily_rows(4, days, prc=10, vol=2e6, shrout=1000),      # SPAC
        daily_rows(5, days, prc=10, vol=1e3, shrout=100000),    # fails liquidity
        daily_rows(6, days, prc=30, vol=1e6, shrout=1000),      # name record ended
    ])
    names = pd.DataFrame([
        names_row(1, 10), names_row(2, 10), names_row(3, 30, shrcd=31),
        names_row(4, 40, siccd=6770), names_row(5, 50), names_row(6, 60, end="2009-01-15"),
    ])
    uni = crsp_universe(names, price_frames(daily), days[-1], top_n=10, min_median_dollar_volume=1e7)
    assert uni["permno"].tolist() == [1]
    assert uni["market_cap"].iloc[0] == pytest.approx(100 * 1e6 + 50 * 1e6)   # both classes
    assert uni["ticker"].iloc[0] == "1"


# --- Compustat -----------------------------------------------------------------

def fundq_rows():
    # fiscal = calendar year; quarters of 2009 and 2010
    rows = []
    for year in (2009, 2010):
        for q in range(1, 5):
            end = T(f"{year}-{3 * q:02d}-01") + pd.offsets.MonthEnd(0)
            rows.append({"gvkey": "001", "datadate": end, "fyearq": year, "fqtr": q,
                         "rdq": end + pd.Timedelta(days=25), "niq": 10.0 * q, "oancfy": 30.0 * q,
                         "capxy": 5.0 * q, "atq": 1000.0 + q, "lctq": 100.0})
    return pd.DataFrame(rows)


def test_ytd_cash_flow_becomes_quarterly():
    p = prepare_fundq(fundq_rows())
    assert p["oancfq"].tolist()[:4] == [30.0, 30.0, 30.0, 30.0]
    assert p["capxq"].tolist()[:4] == [5.0, 5.0, 5.0, 5.0]


def test_ytd_gap_gives_missing_quarter():
    f = fundq_rows()
    p = prepare_fundq(f[~((f["fyearq"] == 2009) & (f["fqtr"] == 2))])
    q3 = p[(p["fyearq"] == 2009) & (p["fqtr"] == 3)]
    assert q3["oancfq"].isna().all()


def test_availability_uses_filing_date_else_90_days():
    filedates = pd.DataFrame({"gvkey": ["001"], "datadate": [T("2009-03-31")],
                              "filedate": [T("2009-05-05")], "srctype": ["10Q"]})
    p = prepare_fundq(fundq_rows(), filedates).set_index("datadate")
    assert p.loc["2009-03-31", "available"] == T("2009-05-05")
    assert p.loc["2009-06-30", "available"] == T("2009-06-30") + pd.Timedelta(days=90)


def test_ttm_and_instant_point_in_time():
    comp = CompustatFundamentals(prepare_fundq(fundq_rows()))
    # 2010-02-15: 2009 Q4 not yet available (90-day fallback) -> latest is 2009 Q3: no 4 quarters
    assert comp.value("001", "net_income", T("2010-02-15")) is None
    assert comp.value("001", "total_assets", T("2010-02-15")) == 1003.0
    # 2010-04-15: 2009 Q1..Q4 known
    assert comp.value("001", "net_income", T("2010-04-15")) == 10 + 20 + 30 + 40
    assert comp.value("001", "operating_cash_flow", T("2010-04-15")) == 120.0
    assert comp.value("001", "net_income", T("2008-12-31")) is None
    assert comp.value("001", "unknown_field", T("2010-04-15")) is None


def test_stale_fundamentals_are_missing():
    comp = CompustatFundamentals(prepare_fundq(fundq_rows()))
    assert comp.value("001", "total_assets", T("2012-06-30")) is None


def test_ccm_link_dates_and_primary():
    links = pd.DataFrame({
        "gvkey": ["A", "B", "C"], "lpermno": [1.0, 1.0, 1.0], "linktype": ["LC", "LU", "LC"],
        "linkprim": ["P", "C", "P"], "linkdt": [T("2000-01-01"), T("2000-01-01"), T("2010-01-01")],
        "linkenddt": [T("2009-12-31"), pd.NaT, pd.NaT]})
    link = CcmLink(links)
    assert link.gvkey(1, T("2005-06-30")) == "A"
    assert link.gvkey(1, T("2015-06-30")) == "C"
    assert link.gvkey(1, T("1999-06-30")) is None
    assert link.gvkey(2, T("2005-06-30")) is None


# --- I/B/E/S -------------------------------------------------------------------

def ibes_fixture(anntims="08:00:00", split=False):
    days = pd.bdate_range("2010-01-01", "2010-06-30")
    cfacpr = np.where(days < T("2010-04-01"), 2.0, 1.0) if split else 1.0
    prc = np.where(days < T("2010-04-01"), 100.0, 50.0) if split else 50.0
    prices = price_frames(daily_rows(1, days, prc=prc, cfacpr=cfacpr, ret=0.0))
    actuals = pd.DataFrame({"ticker": ["AAA"], "measure": ["EPS"], "pdicity": ["QTR"],
                            "pends": [T("2010-03-31")], "anndats": [T("2010-04-20")],
                            "anntims": [anntims], "value": [0.60]})
    consensus = pd.DataFrame({"ticker": ["AAA", "AAA"], "measure": "EPS", "fiscalp": "QTR",
                              "fpi": "6", "statpers": [T("2010-03-18"), T("2010-04-22")],
                              "fpedats": [T("2010-03-31")] * 2,
                              "medest": [1.00 if split else 0.50, 9.99], "numest": [5, 5]})
    link = pd.DataFrame({"ticker": ["AAA"], "permno": [1.0], "sdate": [T("2000-01-01")],
                         "edate": [pd.NaT], "score": [1]})
    return IbesSurprise(actuals, consensus, link), prices["1"]


def test_sue_uses_last_consensus_before_announcement():
    ib, px = ibes_fixture()
    event, sue = ib.latest(1, px, T("2010-04-29"))
    assert sue == pytest.approx((0.60 - 0.50) / 50.0)       # not the 04-22 estimate
    assert event == T("2010-04-20")


def test_sue_restates_consensus_across_a_split():
    ib, px = ibes_fixture(split=True)
    # consensus 1.00 made before a 2:1 split is 0.50 on the post-split basis
    _, sue = ib.latest(1, px, T("2010-04-29"))
    assert sue == pytest.approx((0.60 - 0.50) / 50.0)


def test_after_close_or_unknown_time_is_known_next_day():
    assert available_date(T("2010-04-20"), "16:05:00") == T("2010-04-21")
    assert available_date(T("2010-04-20"), dt.time(9, 0)) == T("2010-04-20")
    assert available_date(T("2010-04-20"), None) == T("2010-04-21")
    ib, px = ibes_fixture(anntims="16:30:00")
    assert ib.latest(1, px, T("2010-04-20")) == (None, None)
    event, _ = ib.latest(1, px, T("2010-04-21"))
    assert event == T("2010-04-21")


def test_old_announcement_is_missing():
    ib, px = ibes_fixture()
    assert ib.latest(1, px, T("2010-04-20") + pd.Timedelta(days=101)) == (None, None)


# --- download --------------------------------------------------------------------

class FakeConn:
    def __init__(self, tables=None):
        self.queries = []
        self.tables = tables or {}

    def query(self, sql, params=None):
        self.queries.append((sql, params))
        return pd.DataFrame({"x": [1, 2]})

    def columns(self, name):
        return self.tables.get(name)


def test_build_sql_applies_filters():
    tables = {k: TABLES[k].candidates[0] for k in TABLES}
    sql, params = build_sql(DATASETS["crsp_daily"], tables, "2001-01-01", "2001-12-31")
    assert "from crsp.dsf t" in sql and "shrcd in (10, 11)" in sql and "exchcd in (1, 2, 3)" in sql
    assert params == ("2001-01-01", "2001-12-31")
    sql, _ = build_sql(DATASETS["comp_fundq"], tables, "2001-01-01", "2001-12-31")
    assert "indfmt = 'INDL'" in sql and "consol = 'C'" in sql


def test_download_resumes_and_skips_optional(tmp_path):
    tables = {k: TABLES[k].candidates[0] for k in TABLES if k != "comp_filedate"}
    conn = FakeConn()
    download(conn, tmp_path, tables, 2001, 2003, only=["crsp_daily", "comp_filedate"], progress=lambda m: None)
    assert len(conn.queries) == 3
    conn2 = FakeConn()
    download(conn2, tmp_path, tables, 2001, 2003, only=["crsp_daily"], progress=lambda m: None)
    assert len(conn2.queries) == 1                     # only the latest year again
    assert len(read_dataset(tmp_path, "crsp_daily")) == 6
    assert len(read_dataset(tmp_path, "crsp_daily", range(2002, 2003))) == 2


def test_resolve_picks_first_complete_candidate():
    spec = TableSpec(("a.t", "b.t", "c.t"), ("x", "y"), "test")
    conn = FakeConn({"b.t": {"x"}, "c.t": {"x", "y", "z"}})
    name, missing = resolve_table(conn, spec)
    assert name == "c.t" and missing["b.t"] == {"y"} and "a.t" in missing


# --- end to end --------------------------------------------------------------------

def test_wrds_source_feeds_the_factor_engine():
    days = pd.bdate_range("2006-01-02", "2010-06-30")
    rng = np.random.default_rng(0)
    rows, names, links = [], [], []
    for i in range(1, 9):
        ret = rng.normal(0.0005, 0.02, len(days))
        rows.append(daily_rows(i, days, prc=10 * np.cumprod(1 + ret), vol=2e6, ret=ret, shrout=1000 * i))
        names.append(names_row(i, 100 + i, siccd=3570 if i % 2 else 2834))
        links.append({"gvkey": f"{i:03d}", "lpermno": float(i), "linktype": "LC", "linkprim": "P",
                      "linkdt": T("2000-01-01"), "linkenddt": pd.NaT})
    f = pd.concat([fundq_rows().assign(gvkey=f"{i:03d}", niq=lambda d, i=i: d["niq"] * i)
                   for i in range(1, 9)])
    prices = price_frames(pd.concat(rows))
    data = WrdsData(prices, pd.DataFrame(names), CompustatFundamentals(prepare_fundq(f)),
                    CcmLink(pd.DataFrame(links)), None)
    src = WrdsSource(data)
    as_of = T("2010-04-30")
    uni = src.universe(prices, as_of, top_n=5, min_median_dollar_volume=1e6)
    assert len(uni) == 5 and uni["market_cap"].is_monotonic_decreasing
    fac = compute_factors(uni, src, prices, as_of)
    assert set(fac["permno"]) == set(uni["permno"])
    assert fac["value"].notna().all() and fac["cash_quality"].notna().all()
    assert fac["momentum"].notna().all() and fac["surprise"].isna().all()
    assert set(fac["sector"]) <= {"BusEq", "Hlth"}        # SIC 3570 / 2834 from CRSP names


class FakeCursor:
    """Stands in for a psycopg server-side cursor over fixed rows."""

    def __init__(self, names, rows):
        from types import SimpleNamespace
        self.description = [SimpleNamespace(name=n) for n in names]
        self.rows = list(rows)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        pass

    def fetchmany(self, n):
        out, self.rows = self.rows[:n], self.rows[n:]
        return out


def _query(monkeypatch, names, rows, batch=2):
    from types import SimpleNamespace
    monkeypatch.setattr(connection, "BATCH_ROWS", batch)
    raw = SimpleNamespace(cursor=lambda name: FakeCursor(names, rows))
    return WrdsConnection(raw).query("select 1")


def test_query_batches_keep_types_across_all_null_batches(monkeypatch):
    from decimal import Decimal
    d = dt.date(2010, 1, 4)
    rows = [(1, None, None, None), (2, None, None, None),      # first batch: all null
            (3, Decimal("1.5"), d, "a"), (4, None, None, None), (5, 2.5, d, "b")]
    df = _query(monkeypatch, ["permno", "ret", "date", "name"], rows)
    assert df["permno"].tolist() == [1, 2, 3, 4, 5]
    assert df["ret"].dtype == "float64" and df["ret"].isna().sum() == 3
    assert pd.api.types.is_datetime64_any_dtype(df["date"]) and df["date"].iloc[2] == T("2010-01-04")
    assert df["name"].iloc[2] == "a" and df["name"].isna().sum() == 3


def test_query_with_no_rows_keeps_columns(monkeypatch):
    df = _query(monkeypatch, ["a", "b"], [])
    assert df.empty and list(df.columns) == ["a", "b"]


def test_download_stops_before_filling_the_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(download_mod, "MIN_FREE_GB", float("inf"))
    conn = FakeConn()
    tables = {k: v.candidates[0] for k, v in TABLES.items()}
    with pytest.raises(SystemExit, match="free up space"):
        download(conn, tmp_path, tables, 2001, 2001, only=["crsp_daily"], progress=lambda m: None)
    assert not conn.queries


def test_implausibly_early_filing_date_uses_fallback():
    q = pd.DataFrame({"gvkey": ["1", "1"], "datadate": [T("2010-03-31"), T("2010-06-30")],
                      "fyearq": [2010, 2010], "fqtr": [1, 2], "oancfy": [1.0, 2.0], "capxy": [1.0, 2.0]})
    fd = pd.DataFrame({"gvkey": ["1", "1"], "datadate": q["datadate"], "srctype": ["10Q", "10Q"],
                       "filedate": [T("2010-03-31"), T("2010-08-05")]})
    assert prepare_fundq(q, fd)["available"].tolist() == [T("2010-06-29"), T("2010-08-05")]


def test_load_wrds_in_slices_matches_loading_everything(tmp_path):
    from factorlab.wrds.source import load_wrds
    days = pd.bdate_range("2009-01-01", "2010-12-31")
    rng = np.random.default_rng(0)
    frames = [daily_rows(p, days, prc=50.0 + p, ret=rng.normal(0, 0.01, len(days)),
                         shrout=1e5) for p in range(1, 12)]
    daily = pd.concat(frames, ignore_index=True)
    daily["vol"] = np.where(daily["permno"] >= 10, 10.0, 1e6)      # 10 and 11 never liquid
    (tmp_path / "crsp_daily").mkdir()
    (tmp_path / "comp_fundq").mkdir()
    for y, g in daily.groupby(daily["date"].dt.year):
        g.to_parquet(tmp_path / "crsp_daily" / f"{y}.parquet", index=False)
    names = pd.DataFrame({"permno": range(1, 12), "permco": [*range(1, 10), 9, 11],  # 10: 2nd class of 9
                          "namedt": T("2000-01-01"), "nameendt": T("2024-12-31")})
    names.to_parquet(tmp_path / "crsp_names.parquet", index=False)
    delist = pd.DataFrame({"permno": [2], "dlstdt": [days[-3]], "dlstcd": [552], "dlret": [-0.5]})
    delist.to_parquet(tmp_path / "crsp_delist.parquet", index=False)
    pd.DataFrame({"gvkey": ["001"], "lpermno": [1.0], "linktype": ["LC"], "linkprim": ["P"],
                  "linkdt": [T("2000-01-01")], "linkenddt": [pd.NaT]}).to_parquet(tmp_path / "ccm_link.parquet")
    pd.DataFrame({"gvkey": ["001", "002"], "datadate": T("2010-03-31"), "fyearq": 2010, "fqtr": 1,
                  "oancfy": 1.0, "capxy": 1.0, "atq": 5.0}).to_parquet(tmp_path / "comp_fundq" / "2010.parquet")

    data = load_wrds(tmp_path, T("2010-01-01"), T("2010-12-31"), progress=lambda m: None)
    full = price_frames(daily, delist)
    assert set(data.prices) == {str(p) for p in range(1, 11)}      # 11 dropped, 10 kept with 9
    for p, frame in data.prices.items():
        pd.testing.assert_frame_equal(frame, full[p], check_freq=False)
