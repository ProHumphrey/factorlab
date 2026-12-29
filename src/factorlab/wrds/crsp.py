"""CRSP daily data -> the same price frames the rest of the project uses, plus the
point-in-time universe.

Price frames are keyed by permno as a string (tickers get reused) and carry:
  close        |prc| (CRSP marks bid/ask midpoints with a negative sign)
  volume       shares traded
  close_split  close / cfacpr (split-adjusted price)
  close_adj    total-return index, including delisting returns
  shares       shares outstanding (shrout is in thousands)

Delisting returns: a stock's final return includes CRSP's delisting return
(dlret). When dlret is missing for a performance-related delisting (codes 500 and
520-584) we use -30% (Shumway 1997), the standard convention; leaving it out
would make the strategy look better than it was.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..universe.ranking import median_dollar_volume

SHUMWAY_DLRET = -0.30
SPAC_SIC = 6770
EXCHANGES = {1: "NYSE", 2: "NYSE American", 3: "Nasdaq"}


def _performance_delisting(code) -> bool:
    return pd.notna(code) and (int(code) == 500 or 520 <= int(code) <= 584)


def delisting_returns(delist: pd.DataFrame) -> pd.DataFrame:
    """permno, dlstdt, dlret with Shumway's fill for missing performance delistings."""
    d = delist.dropna(subset=["dlstdt"]).copy()
    fill = d["dlret"].isna() & d["dlstcd"].map(_performance_delisting)
    d.loc[fill, "dlret"] = SHUMWAY_DLRET
    d = d.dropna(subset=["dlret"])
    d["permno"] = d["permno"].astype("int64")
    return d[["permno", "dlstdt", "dlret"]]


def price_frames(
    daily: pd.DataFrame, delist: pd.DataFrame | None = None,
    calendar: pd.DatetimeIndex | None = None,
) -> dict[str, pd.DataFrame]:
    """Long CRSP daily rows -> permno string -> frame indexed by date.

    calendar: all trading days, needed when `daily` is only a slice of the stocks."""
    df = daily.copy()
    df["permno"] = df["permno"].astype("int64")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["permno", "date"]).drop_duplicates(["permno", "date"], keep="last")
    if delist is not None and not delist.empty:
        dl = delisting_returns(delist)
        # a delisting dated after the last trade earns its return on the next
        # trading day of the CRSP calendar
        if calendar is None:
            calendar = pd.DatetimeIndex(np.sort(df["date"].unique()))
        pos = calendar.searchsorted(dl["dlstdt"])
        dl = dl[pos < len(calendar)].assign(date=calendar[pos[pos < len(calendar)]])
        dl = dl.groupby(["permno", "date"], as_index=False)["dlret"].first()
        df = df.merge(dl, on=["permno", "date"], how="outer").sort_values(["permno", "date"])
        has_dl = df["dlret"].notna()
        df.loc[has_dl, "ret"] = (1 + df.loc[has_dl, "ret"].fillna(0.0)) * (1 + df.loc[has_dl, "dlret"]) - 1
        # drop delisting rows for stocks with no earlier price
        df = df[df["prc"].notna().groupby(df["permno"]).cumsum() > 0]
    prc = df["prc"].abs().where(df["prc"].abs() > 0)
    out = pd.DataFrame({
        "permno": df["permno"].to_numpy(),
        "date": df["date"].to_numpy(),
        "close": prc.to_numpy(),
        "volume": df["vol"].to_numpy(dtype=float),
        "close_split": (prc / df["cfacpr"].where(df["cfacpr"] > 0)).to_numpy(),
        "shares": (df["shrout"] * 1000.0).to_numpy(),
        "ret": pd.to_numeric(df["ret"], errors="coerce").to_numpy(),
    })
    frames: dict[str, pd.DataFrame] = {}
    for permno, g in out.groupby("permno", sort=False):
        g = g.set_index("date").drop(columns="permno")
        r = g.pop("ret").fillna(0.0)   # a missing return carries the level
        r.iloc[0] = 0.0                # level starts at 1 on the first day
        g["close_adj"] = (1.0 + r).cumprod()
        frames[str(permno)] = g
    return frames


def names_on(names: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Name records in force on as_of (one per permno)."""
    open_end = names["nameendt"].isna() | (names["nameendt"] >= as_of)
    live = names[(names["namedt"] <= as_of) & open_end]
    return live.sort_values("namedt").drop_duplicates("permno", keep="last")


def crsp_universe(
    names: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    top_n: int = 1000,
    min_median_dollar_volume: float = 10e6,
    adv_window: int = 60,
    max_price_age_days: int = 7,
) -> pd.DataFrame:
    """Top N companies by market cap on as_of, from CRSP alone.

    Ordinary common shares (share code 10/11) on NYSE, NYSE American or Nasdaq,
    excluding blank-check companies (SIC 6770). A company (permco) with several
    share classes is counted once: its market cap sums all classes, and its most
    liquid class is the trading line, which must pass the liquidity screen.
    """
    as_of = pd.Timestamp(as_of)
    live = names_on(names, as_of)
    live = live[live["shrcd"].isin([10, 11]) & live["exchcd"].isin(list(EXCHANGES))
                & (live["siccd"] != SPAC_SIC)]
    rows = []
    for n in live.itertuples(index=False):
        key = str(int(n.permno))
        px = prices.get(key)
        if px is None:
            continue
        recent = px.loc[:as_of, ["close", "shares"]].dropna()
        if recent.empty or (as_of - recent.index[-1]).days > max_price_age_days:
            continue
        rows.append({
            "permno": int(n.permno), "permco": int(n.permco), "ticker": key,
            "symbol": n.ticker, "name": n.comnam, "exchange": EXCHANGES[int(n.exchcd)],
            "siccd": n.siccd, "close": float(recent["close"].iloc[-1]),
            "price_date": recent.index[-1],
            "class_cap": float(recent["close"].iloc[-1] * recent["shares"].iloc[-1]),
            "median_dollar_volume": median_dollar_volume(px, as_of, adv_window),
        })
    columns = ["rank", "as_of", "permno", "permco", "ticker", "symbol", "name", "exchange",
               "siccd", "market_cap", "median_dollar_volume", "close", "price_date"]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    df["market_cap"] = df.groupby("permco")["class_cap"].transform("sum")
    df = df.dropna(subset=["median_dollar_volume"])
    df = df.sort_values("median_dollar_volume", ascending=False).drop_duplicates("permco")
    df = df[df["median_dollar_volume"] >= min_median_dollar_volume]
    df = df.sort_values("market_cap", ascending=False).head(top_n).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.insert(1, "as_of", as_of)
    return df[columns]
