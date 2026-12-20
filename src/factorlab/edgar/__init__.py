"""SEC EDGAR access: client, ticker universe, and company facts."""

from .client import EdgarClient, EdgarNotFound

__all__ = ["EdgarClient", "EdgarNotFound"]
