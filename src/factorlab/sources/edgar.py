"""EDGAR companyfacts + submissions with Alpaca prices (live trading, diagnostics)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from ..factors.signals import earnings_event_date, event_abnormal_return
from ..fundamentals import field_value
from ..universe import rank_universe
from .base import EventContext


@dataclass
class EdgarSource:
    load_facts: Callable[[int], pd.DataFrame | None]
    load_filings: Callable[[int], pd.DataFrame | None]
    tickers: pd.DataFrame | None = None   # SEC ticker map; only needed for universe()
    name: str = "edgar"
    key: str = "cik"

    def universe(self, prices, as_of, top_n=1000, min_median_dollar_volume=10e6):
        if self.tickers is None:
            raise ValueError("EdgarSource.universe needs the SEC ticker map")
        return rank_universe(self.tickers, self.load_facts, prices, as_of,
                             top_n=top_n, min_median_dollar_volume=min_median_dollar_volume)

    def fundamental(self, cik, field, as_of):
        facts = self.load_facts(cik)
        if facts is None:
            return None
        v = field_value(facts, field, as_of)
        return v.value if v else None

    def sic(self, cik, as_of):
        filings = self.load_filings(cik)
        if filings is None or filings.empty or pd.isna(filings["sic"].iloc[0]):
            return None
        return int(filings["sic"].iloc[0])

    def surprise(self, cik, ticker, ctx: EventContext):
        """Live proxy: 2-day abnormal return around the latest 8-K Item 2.02."""
        event = earnings_event_date(self.load_filings(cik), ctx.known_as_of, ctx.trading_days)
        if event is None:
            return None, None
        px = ctx.prices[ticker]["close_adj"] if ticker in ctx.prices else pd.Series(dtype=float)
        return event, event_abnormal_return(px, ctx.market, event, ctx.as_of)
