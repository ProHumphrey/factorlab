"""WRDS as a data source for the factor engine and backtester (CRSP + Compustat + I/B/E/S)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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


@dataclass
class WrdsData:
    prices: dict[str, pd.DataFrame]
    names: pd.DataFrame
    fundamentals: CompustatFundamentals
    link: CcmLink
    surprise: IbesSurprise | None


def load_wrds(
    root: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    min_cap_ever: float = MIN_CAP_EVER,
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
    daily = need("crsp_daily", years)
    cap = daily["prc"].abs() * daily["shrout"] * 1000.0
    daily = daily[daily["permno"].isin(daily.loc[cap >= min_cap_ever, "permno"].unique())]
    prices = price_frames(daily, read_dataset(root, "crsp_delist"))
    progress(f"  {len(prices):,} stocks")

    progress("loading Compustat ...")
    fundq = prepare_fundq(need("comp_fundq", range(first, pd.Timestamp(end).year + 1)),
                          read_dataset(root, "comp_filedate"))

    actuals = read_dataset(root, "ibes_actuals")
    consensus = read_dataset(root, "ibes_consensus", years)
    ibes_link = read_dataset(root, "ibes_link")
    surprise = None
    if actuals is not None and consensus is not None and ibes_link is not None:
        surprise = IbesSurprise(actuals, consensus, ibes_link)
    else:
        progress("I/B/E/S not downloaded: the surprise signal will be missing")

    return WrdsData(prices, need("crsp_names"), CompustatFundamentals(fundq),
                    CcmLink(need("ccm_link")), surprise)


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
