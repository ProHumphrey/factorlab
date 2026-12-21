"""Portfolio construction (docs/research_plan.md section 5).

1. Candidates: top `n_candidates` by composite score.
2. Walk down the ranking and accept a name unless, against the names already
   accepted, either
     - its correlation with any one of them exceeds `max_pair_corr`
       (near-duplicates: two oil majors, two share classes), or
     - its average correlation exceeds `max_avg_corr` (adds little diversification).
   Names without enough return history are skipped. Every decision is logged.
   Buffer: current holdings still ranked within `hold_rank` are considered
   first (same correlation rules), then the remaining slots are filled from
   the top of the ranking. A holding is sold only once it drops below
   `hold_rank`, which cuts turnover from names hovering around the cutoff.
3. Equal weights, optionally capped so no position exceeds `adv_pct` of its
   20-day median dollar volume at a given AUM (variant C, capacity test). Capped
   weight is redistributed to the other names; what can't be placed stays in cash.

Rebalance frequency (variants A/B) belongs to the backtester, not here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..universe.ranking import median_dollar_volume
from .correlation import correlation_matrix, monthly_returns


@dataclass(frozen=True)
class ConstructionConfig:
    n_candidates: int = 200
    n_holdings: int = 30
    hold_rank: int | None = 45  # keep a holding while ranked <= this; None = no buffer
    corr_months: int = 36
    min_corr_months: int = 24
    max_pair_corr: float = 0.80
    max_avg_corr: float = 0.50
    downside_only: bool = False  # variant D
    min_down_months: int = 8
    aum: float | None = None  # variant C: set to test capacity, e.g. 1e9
    adv_pct: float = 0.05
    adv_window: int = 20


@dataclass
class Portfolio:
    as_of: pd.Timestamp
    weights: pd.Series  # ticker -> weight, sums to 1 - cash
    cash: float
    decisions: pd.DataFrame  # one row per candidate considered
    avg_pair_corr: float  # selected names
    naive_avg_pair_corr: float  # top-n by composite, no correlation screen


def select_holdings(
    ranked_tickers: list[str],
    corr: pd.DataFrame,
    config: ConstructionConfig,
    incumbents: Iterable[str] = (),
) -> tuple[list[str], pd.DataFrame]:
    selected: list[str] = []
    log = []
    decided: set[str] = set()

    def consider(rank: int, t: str, label: str) -> None:
        decided.add(t)
        if t not in corr.index or corr.loc[t].drop(t, errors="ignore").isna().all():
            log.append((rank, t, "skipped", "insufficient return history", np.nan, np.nan, None))
            return
        if not selected:
            selected.append(t)
            log.append((rank, t, label, "", np.nan, np.nan, None))
            return
        c = corr.loc[t, selected]
        if c.isna().all():
            log.append((rank, t, "skipped", "insufficient overlapping history", np.nan, np.nan, None))
            return
        max_c, avg_c, closest = float(c.max()), float(c.mean()), str(c.idxmax())
        if max_c > config.max_pair_corr:
            log.append((rank, t, "skipped", f"corr {max_c:.2f} with {closest}", max_c, avg_c, closest))
        elif avg_c > config.max_avg_corr:
            log.append((rank, t, "skipped", f"avg corr {avg_c:.2f}", max_c, avg_c, closest))
        else:
            selected.append(t)
            log.append((rank, t, label, "", max_c, avg_c, closest))

    held = set(incumbents)
    if held and config.hold_rank:
        for rank, t in enumerate(ranked_tickers[: config.hold_rank], 1):
            if len(selected) >= config.n_holdings:
                break
            if t in held:
                consider(rank, t, "retained")
    for rank, t in enumerate(ranked_tickers, 1):
        if len(selected) >= config.n_holdings:
            break
        if t not in decided:
            consider(rank, t, "selected")
    decisions = pd.DataFrame(
        log,
        columns=["candidate_rank", "ticker", "decision", "reason", "max_corr", "avg_corr", "closest"],
    ).sort_values("candidate_rank", kind="stable", ignore_index=True)
    return selected, decisions


def cap_weights(weights: pd.Series, caps: pd.Series) -> tuple[pd.Series, float]:
    """Water-fill: clip to caps, spread the excess over uncapped names, repeat.
    Returns capped weights and the leftover that stays in cash."""
    w = weights.astype(float).copy()
    caps = caps.reindex(w.index).fillna(np.inf)
    total = float(w.sum())
    fixed = pd.Series(False, index=w.index)
    for _ in range(len(w) + 1):
        over = (w > caps + 1e-15) & ~fixed
        if not over.any():
            break
        w[over] = caps[over]
        fixed |= over
        remaining = total - w[fixed].sum()
        free = ~fixed
        if not free.any() or remaining <= 0:
            break
        w[free] = remaining / free.sum()
    cash = max(total - float(w.sum()), 0.0)
    return w, cash


def _avg_pair_corr(corr: pd.DataFrame, names: list[str]) -> float:
    names = [n for n in names if n in corr.index]
    if len(names) < 2:
        return float("nan")
    sub = corr.loc[names, names].to_numpy()
    return float(np.nanmean(sub[np.triu_indices(len(names), k=1)]))


def construct_portfolio(
    factors: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    as_of: pd.Timestamp | str,
    config: ConstructionConfig = ConstructionConfig(),
    incumbents: Iterable[str] = (),
) -> Portfolio:
    """factors: output of compute_factors (needs ticker, composite, composite_rank).
    incumbents: names currently held, for the hold_rank buffer."""
    as_of = pd.Timestamp(as_of)
    ranked = factors.dropna(subset=["composite"]).sort_values("composite_rank")
    candidates = ranked["ticker"].head(config.n_candidates).tolist()

    rets = monthly_returns(prices, candidates, as_of, config.corr_months)
    corr = correlation_matrix(
        rets, config.downside_only, config.min_corr_months, config.min_down_months
    )
    selected, decisions = select_holdings(candidates, corr, config, incumbents)

    weights = pd.Series(1.0 / len(selected), index=selected) if selected else pd.Series(dtype=float)
    cash = 0.0
    if config.aum and selected:
        adv = pd.Series(
            {t: median_dollar_volume(prices[t], as_of, config.adv_window) or 0.0 for t in selected}
        )
        caps = config.adv_pct * adv / config.aum
        weights, cash = cap_weights(weights, caps)

    return Portfolio(
        as_of=as_of,
        weights=weights,
        cash=cash,
        decisions=decisions,
        avg_pair_corr=_avg_pair_corr(corr, selected),
        naive_avg_pair_corr=_avg_pair_corr(corr, candidates[: config.n_holdings]),
    )
