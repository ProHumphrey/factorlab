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

from ..factors import EngineConfig, compute_factors
from ..portfolio import ConstructionConfig, construct_portfolio
from ..universe import rank_universe


def config_key(engine: EngineConfig, construction: ConstructionConfig, universe: dict) -> str:
    blob = json.dumps(
        {"engine": asdict(engine), "construction": asdict(construction), "universe": universe},
        sort_keys=True, default=str,
    )
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def build_targets(
    dates: pd.DatetimeIndex,
    tickers: pd.DataFrame,
    load_facts: Callable[[int], pd.DataFrame | None],
    load_filings: Callable[[int], pd.DataFrame | None],
    prices: dict[str, pd.DataFrame],
    cache_root: Path,
    engine: EngineConfig = EngineConfig(),
    construction: ConstructionConfig = ConstructionConfig(),
    universe: dict | None = None,
    progress: Callable[[str], None] = print,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """signal date -> frame(ticker, weight, bench_weight)."""
    universe = universe or {"top_n": 1000, "min_median_dollar_volume": 10e6}
    cache = cache_root / config_key(engine, construction, universe)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps(
        {"engine": asdict(engine), "construction": asdict(construction), "universe": universe},
        indent=2, default=str,
    ))

    out: dict[pd.Timestamp, pd.DataFrame] = {}
    for i, d in enumerate(dates, 1):
        path = cache / f"{d:%Y-%m-%d}.parquet"
        if path.exists():
            out[d] = pd.read_parquet(path)
            continue
        uni = rank_universe(tickers, load_facts, prices, d, **universe)
        if uni.empty:
            progress(f"{d:%Y-%m-%d}: empty universe, skipped")
            continue
        fac = compute_factors(uni, load_facts, load_filings, prices, d, engine)
        pf = construct_portfolio(fac, prices, d, construction)
        bench = uni.set_index("ticker")["market_cap"]
        frame = (
            pd.DataFrame({"weight": pf.weights, "bench_weight": bench / bench.sum()})
            .fillna(0.0)
            .rename_axis("ticker")
            .reset_index()
        )
        frame.to_parquet(path, index=False)
        out[d] = frame
        progress(f"[{i}/{len(dates)}] {d:%Y-%m-%d}: {len(pf.weights)} holdings, "
                 f"universe {len(uni)}")
    return out
