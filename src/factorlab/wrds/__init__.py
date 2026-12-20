"""WRDS adapter: CRSP, Compustat and I/B/E/S for the historical backtest.

Raw WRDS data is licensed to you: it stays in DATA_DIR/wrds and is never committed.
"""

from .source import WrdsData, WrdsSource, load_wrds

__all__ = ["WrdsData", "WrdsSource", "load_wrds"]
