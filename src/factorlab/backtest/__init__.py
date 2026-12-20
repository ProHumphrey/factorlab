"""Backtesting: cached targets, daily simulation with costs, metrics, guardrails."""

from .costs import CostModel
from .registry import HoldoutError, Registry
from .simulate import SimulationResult, Target, simulate

__all__ = ["CostModel", "HoldoutError", "Registry", "SimulationResult", "Target", "simulate"]
