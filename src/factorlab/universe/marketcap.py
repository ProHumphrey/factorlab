"""Point-in-time market cap = raw price x share count, adjusted for splits.

Share counts are reported at a past date d (cover page or balance sheet). If the
stock split between d and the pricing date t, the reported count is in old units.
With split factor f(t) = raw close / split-adjusted close:

    shares at t = shares reported at d x f(d) / f(t)

e.g. a 4:1 split: f = 4 before, 1 after, so 1,000 old shares -> 4,000 new shares.
"""

from __future__ import annotations

import pandas as pd

from ..fundamentals import PitValue, field_value

# Most recent of these wins; instants beat the weighted average on ties.
SHARE_FIELDS = ("shares_outstanding", "diluted_shares_avg")
MAX_PRICE_STALENESS_DAYS = 5


def shares_for_market_cap(
    facts: pd.DataFrame, as_of: pd.Timestamp | str, max_staleness_days: int = 300
) -> PitValue | None:
    best: PitValue | None = None
    for name in SHARE_FIELDS:
        v = field_value(facts, name, as_of, max_staleness_days)
        if v is not None and v.value > 0 and (best is None or v.period_end > best.period_end):
            best = v
    return best


def _value_on_or_before(series: pd.Series, date: pd.Timestamp) -> tuple[pd.Timestamp, float] | None:
    s = series.loc[:date].dropna()
    if s.empty:
        return None
    return s.index[-1], float(s.iloc[-1])


def market_cap(
    prices: pd.DataFrame, shares: PitValue, as_of: pd.Timestamp | str
) -> tuple[float, pd.Timestamp] | None:
    """Market cap and the price date used, or None if no recent price.

    prices: one ticker's frame indexed by date with `close` (raw) and `close_split`.
    """
    as_of = pd.Timestamp(as_of)
    last = _value_on_or_before(prices["close"], as_of)
    if last is None or (as_of - last[0]).days > MAX_PRICE_STALENESS_DAYS:
        return None
    price_date, close = last

    factor = (prices["close"] / prices["close_split"]).dropna()
    f_t = _value_on_or_before(factor, price_date)
    if f_t is None:
        return None
    # If shares were reported before price history starts, assume no split in between.
    f_d = _value_on_or_before(factor, shares.period_end) or (factor.index[0], float(factor.iloc[0]))
    return close * shares.value * f_d[1] / f_t[1], price_date
