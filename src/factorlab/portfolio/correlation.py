"""Monthly return correlations, over all months or down-market months only.

Plan variant D: correlations rise in sell-offs, so names that look diversified in
calm markets can fall together. Estimating on down months only targets that.
With 36 months of history there are typically 12-15 down months, so the estimate
is noisy; `min_periods` guards against pairs with too little overlap.
"""

from __future__ import annotations

import pandas as pd


def monthly_returns(
    prices: dict[str, pd.DataFrame],
    tickers: list[str],
    as_of: pd.Timestamp,
    months: int = 36,
) -> pd.DataFrame:
    """Month-end total returns (close_adj), complete months only, last `months`."""
    closes = {}
    for t in tickers:
        if t in prices:
            px = prices[t]["close_adj"].loc[:as_of].dropna()
            if not px.empty:
                closes[t] = px.resample("ME").last()
    if not closes:
        return pd.DataFrame()
    monthly = pd.DataFrame(closes)
    if monthly.index[-1] > as_of:  # in-progress month
        monthly = monthly.iloc[:-1]
    return monthly.pct_change(fill_method=None).iloc[1:].tail(months)


def down_months(returns: pd.DataFrame) -> pd.Index:
    """Months where the equal-weighted average of the given names fell."""
    market = returns.mean(axis=1, skipna=True)
    return market.index[market < 0]


def correlation_matrix(
    returns: pd.DataFrame,
    downside_only: bool = False,
    min_periods: int = 24,
    min_down_periods: int = 8,
) -> pd.DataFrame:
    if downside_only:
        returns = returns.loc[down_months(returns)]
        min_periods = min_down_periods
    return returns.corr(min_periods=min_periods)
