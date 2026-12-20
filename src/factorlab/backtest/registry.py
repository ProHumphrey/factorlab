"""Research discipline in code: every run is logged, and the holdout runs once.

- trials.csv records every backtest (config, period, monthly Sharpe). The Deflated
  Sharpe Ratio uses all of them, so trying more variants automatically raises the
  bar a result has to clear.
- A run touching the held-out period (plan section 6: 2015 onward) needs
  `final=True` and writes HOLDOUT_LOCK.json. A second holdout run is refused unless
  forced, and a forced run is recorded as such.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HOLDOUT_START = pd.Timestamp("2015-01-01")
TRIAL_COLUMNS = [
    "timestamp", "run_id", "label", "config", "start", "end", "months",
    "sharpe_monthly", "holdout", "forced",
]


class HoldoutError(RuntimeError):
    pass


@dataclass(frozen=True)
class Registry:
    root: Path
    holdout_start: pd.Timestamp = HOLDOUT_START

    @property
    def trials_path(self) -> Path:
        return self.root / "trials.csv"

    @property
    def lock_path(self) -> Path:
        return self.root / "HOLDOUT_LOCK.json"

    def touches_holdout(self, end: pd.Timestamp) -> bool:
        return pd.Timestamp(end) >= self.holdout_start

    def check(self, end: pd.Timestamp, final: bool, force: bool = False) -> None:
        """Raise unless this run is allowed. Call before simulating."""
        if not self.touches_holdout(end):
            return
        if not final:
            raise HoldoutError(
                f"Period ends {pd.Timestamp(end):%Y-%m-%d}, inside the holdout "
                f"(from {self.holdout_start:%Y-%m-%d}). Develop on earlier data, or pass "
                "final=True for the single pre-registered holdout run."
            )
        if self.lock_path.exists() and not force:
            lock = json.loads(self.lock_path.read_text())
            raise HoldoutError(
                f"The holdout was already run on {lock['timestamp']} (run {lock['run_id']}). "
                "Re-running it turns the holdout into development data. force=True "
                "overrides this and is recorded in trials.csv."
            )

    def trial_sharpes(self) -> list[float]:
        if not self.trials_path.exists():
            return []
        return pd.read_csv(self.trials_path)["sharpe_monthly"].dropna().tolist()

    def record(
        self,
        label: str,
        config: dict,
        start: pd.Timestamp,
        end: pd.Timestamp,
        monthly_returns: pd.Series,
        final: bool = False,
        force: bool = False,
    ) -> str:
        config_json = json.dumps(config, sort_keys=True, default=str)
        stamp = pd.Timestamp.now().isoformat(timespec="seconds")
        run_id = hashlib.sha1(f"{config_json}{stamp}".encode()).hexdigest()[:10]
        r = monthly_returns.dropna()
        sharpe = float(r.mean() / r.std()) if len(r) > 1 and r.std() > 0 else float("nan")
        holdout = self.touches_holdout(end)
        row = pd.DataFrame(
            [[stamp, run_id, label, config_json, pd.Timestamp(start).date(), pd.Timestamp(end).date(),
              len(r), sharpe, holdout, force]],
            columns=TRIAL_COLUMNS,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        row.to_csv(self.trials_path, mode="a", header=not self.trials_path.exists(), index=False)
        if holdout and final:
            self.lock_path.write_text(json.dumps(
                {"timestamp": stamp, "run_id": run_id, "label": label, "forced": force}, indent=2
            ))
        return run_id
