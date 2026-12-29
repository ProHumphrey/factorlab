"""Trading cost model: half-spread + square-root market impact.

Cost per unit of NAV traded in stock i:

    half_spread + impact_coef * sigma_i * sqrt(trade_value_i / ADV_i)

sigma_i is daily return volatility and ADV_i the median daily dollar volume, both
over the last 20 days. The square-root law (e.g. Almgren et al. 2005; Tóth et al.
2011) with a coefficient near 1 is a standard, deliberately conservative choice.
Impact scales with fund size (`aum`), which is what the capacity test varies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    half_spread_bps: float = 5.0
    impact_coef: float = 1.0
    aum: float = 10e6
    missing_data_cost_bps: float = 100.0  # charged when ADV or vol is unknown

    def cost(self, trades: pd.Series, adv: pd.Series, sigma: pd.Series) -> pd.Series:
        """Cost as a fraction of NAV, per stock. trades = weight changes."""
        size = trades.abs()
        adv = adv.reindex(size.index)
        sigma = sigma.reindex(size.index)
        known = adv.gt(0) & sigma.notna()
        participation = (size * self.aum / adv.where(known)).clip(lower=0)
        unit = self.half_spread_bps / 1e4 + self.impact_coef * sigma * np.sqrt(participation)
        unit = unit.where(known, self.missing_data_cost_bps / 1e4)
        return size * unit


def rolling_liquidity(
    close: pd.DataFrame, volume: pd.DataFrame, close_adj: pd.DataFrame, window: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(median dollar volume, daily return volatility), both trailing `window` days,
    lagged one day so the cost of trading on day t uses data up to t-1."""
    adv = (close * volume).rolling(window, min_periods=window // 2).median().shift(1)
    sigma = close_adj.pct_change(fill_method=None).rolling(window, min_periods=window // 2).std().shift(1)
    return adv, sigma


def recost(daily: pd.DataFrame, half_spread_bps: float, base_bps: float) -> pd.Series:
    """Net returns of a finished simulation under another half-spread.

    The spread is charged on every dollar traded (twice the one-way turnover), so
    moving it shifts each day's cost linearly; impact is unchanged. Exact, except that
    the flat charge for stocks with unknown volume moves too (slightly conservative)."""
    extra = 2.0 * daily["turnover"] * (half_spread_bps - base_bps) / 1e4
    return (1 + daily["ret_gross"]) * (1 - (daily["cost"] + extra)) - 1
