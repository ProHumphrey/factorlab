"""WRDS as a data source for the factor engine and backtester (CRSP + Compustat + I/B/E/S)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..sources.base import EventContext
from .compustat import CcmLink, CompustatFundamentals, prepare_fundq
from .crsp import crsp_universe, names_on, price_frames
from .download import read_dataset
from .ibes import IbesSurprise

# Stocks that never reach this market cap in the loaded period can't be in a
# top-1,000 universe, so they aren't loaded (saves memory; no look-ahead, since it
# only ever removes stocks too small to matter on any date).
MIN_CAP_EVER = 250e6
LOOKBACK_YEARS = 4   # 3-year downside risk, 36-month correlations, 12-1 momentum
# Likewise the universe needs a 60-day median dollar volume of at least $10M, so a
# company none of whose share classes traded $10M on 20 days is never eligible.
LIQUID_DOLLAR_VOLUME = 10e6   # must not exceed the universe's own screen
MIN_LIQUID_DAYS = 20
PRICE_SLICES = 8   # prices are loaded in this many groups of stocks


@dataclass
class WrdsData:
    prices: dict[str, pd.DataFrame]
    names: pd.DataFrame
    fundamentals: CompustatFundamentals
    link: CcmLink
    surprise: IbesSurprise | None


def loadable_permnos(
    root: Path, years: range, names: pd.DataFrame, min_cap_ever: float = MIN_CAP_EVER,
    min_liquid_days: int = MIN_LIQUID_DAYS,
) -> tuple[list[int], pd.DatetimeIndex]:
    """(permnos that could ever enter the universe, trading days), one year at a time."""
    big: set[int] = set()
    liquid_days, days = [], []
    for y in years:
        d = read_dataset(root, "crsp_daily", range(y, y + 1), ["permno", "date", "prc", "vol", "shrout"])
        if d is None or d.empty:
            continue
        prc = d["prc"].abs()
        big |= set(d.loc[prc * d["shrout"] * 1000.0 >= min_cap_ever, "permno"].astype("int64"))
        liquid_days.append((prc * d["vol"] >= LIQUID_DOLLAR_VOLUME).groupby(d["permno"]).sum())
        days.append(d["date"].unique())
    if not days:
        raise FileNotFoundError("crsp_daily not downloaded; run scripts/fetch_wrds.py")
    count = pd.concat(liquid_days).groupby(level=0).sum()
    liquid = set(count.index[count >= min_liquid_days].astype("int64"))
    # keep every class of a company with a liquid class: its market cap sums them all
    companies = names.loc[names["permno"].isin(liquid), "permco"].unique()
    classes = set(names.loc[names["permco"].isin(companies), "permno"].astype("int64"))
    calendar = pd.DatetimeIndex(sorted(set(pd.to_datetime(np.concatenate(days)))))
    return sorted(big & classes), calendar


def load_wrds(
    root: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    min_cap_ever: float = MIN_CAP_EVER,
    min_liquid_days: int = MIN_LIQUID_DAYS,
    progress: Callable[[str], None] = print,
) -> WrdsData:
    first = pd.Timestamp(start).year - LOOKBACK_YEARS
    years = range(first, pd.Timestamp(end).year + 1)

    def need(name: str, yrs: range | None = None) -> pd.DataFrame:
        df = read_dataset(root, name, yrs)
        if df is None:
            raise FileNotFoundError(f"{name} not downloaded; run scripts/fetch_wrds.py")
        return df

    progress("loading CRSP daily ...")
    names = need("crsp_names")
    permnos, calendar = loadable_permnos(root, years, names, min_cap_ever, min_liquid_days)
    delist = read_dataset(root, "crsp_delist")
    prices: dict[str, pd.DataFrame] = {}
    for k in range(PRICE_SLICES):
        part = permnos[k::PRICE_SLICES]
        if part:
            daily = read_dataset(root, "crsp_daily", years, filters=[("permno", "in", part)])
            dl = None if delist is None else delist[delist["permno"].isin(part)]
            prices |= price_frames(daily, dl, calendar)
    progress(f"  {len(prices):,} stocks")

    progress("loading Compustat ...")
    ccm = need("ccm_link")
    ccm = ccm[ccm["lpermno"].isin(permnos)]
    firms = [("gvkey", "in", sorted(ccm["gvkey"].unique()))]
    fundq = prepare_fundq(read_dataset(root, "comp_fundq", years, filters=firms),
                          read_dataset(root, "comp_filedate", filters=firms))

    ibes_link = read_dataset(root, "ibes_link")
    actuals = consensus = None
    if ibes_link is not None:
        ibes_link = ibes_link[ibes_link["permno"].isin(permnos)]
        followed = [("ticker", "in", sorted(ibes_link["ticker"].unique()))]
        actuals = read_dataset(root, "ibes_actuals", filters=followed)
        consensus = read_dataset(root, "ibes_consensus", years, filters=followed)
    surprise = None
    if actuals is not None and consensus is not None and ibes_link is not None:
        surprise = IbesSurprise(actuals, consensus, ibes_link)
    else:
        progress("I/B/E/S not downloaded: the surprise signal will be missing")

    return WrdsData(prices, names, CompustatFundamentals(fundq), CcmLink(ccm), surprise)


@dataclass
class WrdsSource:
    data: WrdsData
    name: str = "wrds"
    key: str = "permno"

    def __post_init__(self):
        self._names = {p: d.sort_values("namedt") for p, d in self.data.names.groupby("permno")}

    def universe(self, prices, as_of, top_n=1000, min_median_dollar_volume=10e6):
        return crsp_universe(self.data.names, prices, as_of, top_n, min_median_dollar_volume)

    def fundamental(self, permno, field, as_of):
        gvkey = self.data.link.gvkey(permno, as_of)
        return None if gvkey is None else self.data.fundamentals.value(gvkey, field, as_of)

    def sic(self, permno, as_of):
        """Historical SIC from CRSP's name history (point in time)."""
        d = self._names.get(permno)
        if d is None:
            return None
        live = names_on(d, as_of)
        if live.empty or pd.isna(live["siccd"].iloc[0]) or int(live["siccd"].iloc[0]) == 0:
            return None
        return int(live["siccd"].iloc[0])

    def surprise(self, permno, ticker, ctx: EventContext):
        if self.data.surprise is None:
            return None, None
        return self.data.surprise.latest(permno, ctx.prices.get(ticker), ctx.known_as_of)
