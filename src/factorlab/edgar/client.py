"""Rate-limited HTTP client for SEC EDGAR.

SEC fair-access policy: at most 10 requests/second and a User-Agent that identifies
you. See https://www.sec.gov/os/webmaster-faq#developers
"""

from __future__ import annotations

import threading
import time
from typing import Any

import requests

from ..config import get_settings

DATA_BASE = "https://data.sec.gov"
WWW_BASE = "https://www.sec.gov"

_RETRY_STATUS = {403, 429, 500, 502, 503, 504}


class EdgarNotFound(Exception):
    """The requested resource does not exist (e.g. a CIK with no XBRL facts)."""


class EdgarClient:
    def __init__(
        self,
        user_agent: str | None = None,
        max_requests_per_second: float = 8.0,
        timeout: float = 30.0,
        retries: int = 4,
    ) -> None:
        user_agent = user_agent or get_settings().sec_user_agent
        if not user_agent:
            raise ValueError(
                "SEC requires a User-Agent identifying you. Set SEC_USER_AGENT in .env, "
                'e.g. SEC_USER_AGENT="Your Name your.email@example.com"'
            )
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        )
        self._min_interval = 1.0 / max_requests_per_second
        self._last_request = 0.0
        self._lock = threading.Lock()
        self._timeout = timeout
        self._retries = retries

    def _throttle(self) -> None:
        with self._lock:
            wait = self._last_request + self._min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def get_json(self, url: str) -> Any:
        response: requests.Response | None = None
        for attempt in range(self._retries + 1):
            self._throttle()
            try:
                response = self._session.get(url, timeout=self._timeout)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self._retries:
                    raise
                time.sleep(2**attempt)
                continue
            if response.status_code == 200:
                return response.json()
            if response.status_code == 404:
                raise EdgarNotFound(url)
            if response.status_code in _RETRY_STATUS and attempt < self._retries:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
        assert response is not None
        response.raise_for_status()

    def company_facts(self, cik: int) -> dict[str, Any]:
        """All XBRL facts a company has reported: /api/xbrl/companyfacts/CIK##########.json"""
        return self.get_json(f"{DATA_BASE}/api/xbrl/companyfacts/CIK{int(cik):010d}.json")

    def submissions(self, cik: int) -> dict[str, Any]:
        """Company metadata (SIC code) and recent filings: /submissions/CIK##########.json"""
        return self.get_json(f"{DATA_BASE}/submissions/CIK{int(cik):010d}.json")

    def company_tickers_exchange(self) -> dict[str, Any]:
        """SEC's ticker -> CIK -> exchange map."""
        return self.get_json(f"{WWW_BASE}/files/company_tickers_exchange.json")
