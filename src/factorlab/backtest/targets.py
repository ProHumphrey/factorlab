"""Target weights per signal date, cached so simulations can be rerun cheaply.

For each signal date: universe -> factor scores -> portfolio. Also stores the
universe's cap weights, which define the benchmark. Results are cached under a
directory named by a hash of every setting that affects them, so changing a
setting can never silently reuse stale targets. Building is resumable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import pandas as pd

from ..factors import EngineConfig, compute_factors, smooth_scores
from ..portfolio import ConstructionConfig, construct_portfolio
from ..sources.base import DataSource


# Settings added after caches existed: left out of the key while off (None), so
# turning them on gets a new cache but existing caches stay valid.
_OPTIONAL_ENGINE = ("surprise_decay_days", "smooth_months")


def _settings(engine: EngineConfig, construction: ConstructionConfig, universe: dict) -> dict:
    eng = {k: v for k, v in asdict(engine).items() if not (k in _OPTIONAL_ENGINE and v is None)}
    return {"engine": eng, "construction": asdict(construction), "universe": universe}


def config_key(engine: EngineConfig, construction: ConstructionConfig, universe: dict) -> str:
    blob = json.dumps(_settings(engine, construction, universe), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def build_targets(
    dates: pd.DatetimeIndex,
    source: DataSource,
    prices: dict[str, pd.DataFrame],
    cache_root: Path,
    engine: EngineConfig = EngineConfig(),
    construction: ConstructionConfig = ConstructionConfig(),
    universe: dict | None = None,
    progress: Callable[[str], None] = print,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """signal date -> frame(ticker, weight, bench_weight).

    Dates are built in order: each portfolio depends on the previous one's
    holdings (hold_rank buffer) and, for variant F, on earlier months' scores,
    so the cache must be filled sequentially. Unsmoothed scores are saved
    under <cache>/factors."""
    universe = universe or {"top_n": 1000, "min_median_dollar_volume": 10e6}
    cache = cache_root / config_key(engine, construction, universe)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps(
        _settings(engine, construction, universe), indent=2, default=str,
    ))
    factors_dir = cache / "factors"  # unsmoothed scores per date, for variant F
    factors_dir.mkdir(exist_ok=True)

    out: dict[pd.Timestamp, pd.DataFrame] = {}
    held: list[str] = []  # previous date's holdings, for the hold_rank buffer
    history: list[pd.DataFrame] = []  # earlier dates' unsmoothed scores, newest first
    keep = max((engine.smooth_months or 1) - 1, 0)
    for i, d in enumerate(dates, 1):
        path = cache / f"{d:%Y-%m-%d}.parquet"
        fpath = factors_dir / f"{d:%Y-%m-%d}.parquet"
        if path.exists():
            out[d] = pd.read_parquet(path)
            held = out[d].loc[out[d]["weight"] > 0, "ticker"].tolist()
            if keep:
                if not fpath.exists():
                    raise RuntimeError(f"{fpath} missing: delete {cache} and rebuild")
                history = [pd.read_parquet(fpath), *history][:keep]
            continue
        uni = source.universe(prices, d, **universe)
        if uni.empty:
            progress(f"{d:%Y-%m-%d}: empty universe, skipped")
            continue
        if fpath.exists():  # scored on an earlier, interrupted run
            raw = pd.read_parquet(fpath)
        else:
            raw = compute_factors(uni, source, prices, d, engine)
            raw.to_parquet(fpath, index=False)
        fac = smooth_scores(raw, history, engine) if keep else raw
        history = [raw, *history][:keep]
        pf = construct_portfolio(fac, prices, d, construction, incumbents=held)
        bench = uni.set_index("ticker")["market_cap"]
        frame = (
            pd.DataFrame({"weight": pf.weights, "bench_weight": bench / bench.sum()})
            .fillna(0.0)
            .rename_axis("ticker")
            .reset_index()
        )
        frame.to_parquet(path, index=False)
        out[d] = frame
        held = list(pf.weights.index[pf.weights > 0])
        progress(f"[{i}/{len(dates)}] {d:%Y-%m-%d}: {len(pf.weights)} holdings, "
                 f"universe {len(uni)}")
    return out
