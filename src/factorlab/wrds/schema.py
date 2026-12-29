"""Every WRDS table and column the project reads, in one place.

Each logical table lists candidate `schema.table` names, tried in order; the first
one that exists with all the required columns is used. `scripts/wrds_check.py`
runs this resolution against the live database and reports anything missing, so a
renamed table or column is a one-line fix here rather than a debugging session.

Names follow the legacy CRSP "SIZ" format (crsp.dsf etc.), which CRSP froze at the
end of 2024; the newer "CIZ" format uses different names and isn't covered yet.
All names below were found on WRDS on 2026-12-23 (University of Toronto access).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TableSpec:
    candidates: tuple[str, ...]
    columns: tuple[str, ...]
    description: str
    optional: bool = False   # the pipeline has a fallback if it's missing


TABLES: dict[str, TableSpec] = {
    "crsp_daily": TableSpec(
        ("crsp.dsf", "crsp_a_stock.dsf"),
        ("permno", "date", "prc", "vol", "ret", "shrout", "cfacpr"),
        "CRSP daily stock file: prices, volume, returns, shares, split factor",
    ),
    "crsp_names": TableSpec(
        ("crsp.dsenames", "crsp_a_stock.dsenames"),
        ("permno", "permco", "namedt", "nameendt", "shrcd", "exchcd", "siccd", "ticker", "comnam"),
        "CRSP name history: share code, exchange, SIC over time",
    ),
    "crsp_delist": TableSpec(
        ("crsp.dsedelist", "crsp_a_stock.dsedelist"),
        ("permno", "dlstdt", "dlstcd", "dlret"),
        "CRSP delisting returns (survivorship-bias-free returns)",
    ),
    "ccm_link": TableSpec(
        ("crsp.ccmxpf_lnkhist", "crsp_a_ccm.ccmxpf_lnkhist"),
        ("gvkey", "lpermno", "linktype", "linkprim", "linkdt", "linkenddt"),
        "CRSP/Compustat merged link: permno <-> gvkey over time",
    ),
    "comp_fundq": TableSpec(
        ("comp.fundq", "comp_na_daily_all.fundq"),
        ("gvkey", "datadate", "fyearq", "fqtr", "rdq", "indfmt", "datafmt", "popsrc", "consol",
         "niq", "saleq", "oiadpq", "oancfy", "capxy", "atq", "lctq", "ltq", "ceqq", "cheq",
         "dlttq", "cshoq"),
        "Compustat quarterly fundamentals",
    ),
    "comp_filedate": TableSpec(
        ("comp.co_filedate", "comp_na_daily_all.co_filedate"),
        ("gvkey", "datadate", "filedate", "srctype"),
        "SEC filing dates of Compustat periods (point-in-time availability)",
        optional=True,
    ),
    "ibes_actuals": TableSpec(
        ("ibes.actu_epsus",),
        ("ticker", "measure", "pdicity", "pends", "anndats", "anntims", "value"),
        "I/B/E/S actual EPS, unadjusted, with announcement date and time",
    ),
    "ibes_consensus": TableSpec(
        ("ibes.statsumu_epsus",),
        ("ticker", "measure", "fiscalp", "fpi", "statpers", "fpedats", "medest", "numest"),
        "I/B/E/S consensus EPS forecasts, unadjusted",
    ),
    "ibes_link": TableSpec(
        ("wrdsapps_link_crsp_ibes.ibcrsphist", "wrdsapps.ibcrsphist"),
        ("ticker", "permno", "sdate", "edate", "score"),
        "WRDS I/B/E/S ticker <-> CRSP permno link",
    ),
}


def split_name(qualified: str) -> tuple[str, str]:
    schema, table = qualified.split(".", 1)
    return schema, table
