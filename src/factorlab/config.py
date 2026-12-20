"""Settings loaded from environment variables / a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    sec_user_agent: str | None
    alpaca_api_key: str | None
    alpaca_secret_key: str | None
    alpaca_paper: bool
    data_dir: Path

    @property
    def facts_dir(self) -> Path:
        return self.data_dir / "edgar" / "companyfacts"

    @property
    def submissions_dir(self) -> Path:
        return self.data_dir / "edgar" / "submissions"

    @property
    def live_dir(self) -> Path:
        return self.data_dir / "live"

    @property
    def factors_dir(self) -> Path:
        return self.data_dir / "factors"

    @property
    def prices_dir(self) -> Path:
        return self.data_dir / "prices" / "daily"

    @property
    def universe_dir(self) -> Path:
        return self.data_dir / "universe"

    @property
    def wrds_dir(self) -> Path:
        """Licensed WRDS extracts: never commit or share."""
        return self.data_dir / "wrds"

    @property
    def reference_dir(self) -> Path:
        return self.data_dir / "reference"


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        sec_user_agent=os.getenv("SEC_USER_AGENT") or None,
        alpaca_api_key=os.getenv("ALPACA_API_KEY") or None,
        alpaca_secret_key=os.getenv("ALPACA_SECRET_KEY") or None,
        alpaca_paper=os.getenv("ALPACA_PAPER", "true").strip().lower() in {"1", "true", "yes"},
        data_dir=Path(os.getenv("DATA_DIR", "data")),
    )
