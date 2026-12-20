"""Signals, sector-neutral scoring and the composite score."""

from .engine import DEFAULT_WEIGHTS, SIGNALS, EngineConfig, compute_factors, score
from .sectors import ff12

__all__ = ["DEFAULT_WEIGHTS", "SIGNALS", "EngineConfig", "compute_factors", "ff12", "score"]
