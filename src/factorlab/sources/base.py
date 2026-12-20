"""What the factor engine and backtester need from a data source.

Two sources implement this: EDGAR + Alpaca (live, diagnostics) and WRDS
(CRSP + Compustat + I/B/E/S, historical research). Everything above this layer
(scoring, portfolio construction, simulation) is shared, so a backtest and the
live runner differ only in where the inputs come from.

Companies are identified by `key` (cik for EDGAR, permno for CRSP). Price frames
are keyed by the universe's `ticker` column, which for CRSP is the permno as a
string, because tickers get reused over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class EventContext:
    """Shared inputs for the earnings-surprise signal on one signal date."""

    prices: dict[str, pd.DataFrame]
    market: pd.Series              # equal-weighted universe index (close_adj level)
    trading_days: pd.DatetimeIndex
    as_of: pd.Timestamp            # signal date (close)
    known_as_of: pd.Timestamp      # as_of minus the filing lag: latest usable release date


class DataSource(Protocol):
    name: str
    key: str

    def universe(
        self,
        prices: dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
        top_n: int = 1000,
        min_median_dollar_volume: float = 10e6,
    ) -> pd.DataFrame:
        """Ranked universe; needs columns key, ticker, market_cap."""

    def fundamental(self, company, field: str, as_of: pd.Timestamp) -> float | None:
        """Point-in-time value of a field from concepts.FIELDS (TTM for flows)."""

    def sic(self, company, as_of: pd.Timestamp) -> int | None:
        """SIC code used for the FF12 sector."""

    def surprise(
        self, company, ticker: str, ctx: EventContext
    ) -> tuple[pd.Timestamp | None, float | None]:
        """(event date, surprise value) for the latest earnings release known by then."""
