"""Run every registered variant on the development period (2000-2014), one at a time.

Variants already in trials.csv (same label) are skipped, so this resumes and never
records the same variant twice. Each run is followed by its 10/20 bps cost check.

    uv run python scripts/run_variants.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from factorlab.backtest import Registry
from factorlab.config import get_settings

END = "2014-12-31"
VARIANTS = {   # label -> (start, extra arguments); definitions in docs/research_plan.md
    "B default (hold-rank 45)": ("2000-01-01", []),
    "F 3-month scores": ("2000-01-01", ["--smooth", "3"]),
    "G hold-rank 60": ("2000-01-01", ["--hold-rank", "60"]),
    "E surprise decay": ("2000-01-01", ["--surprise-decay"]),
    "D downside correlation": ("2000-01-01", ["--downside-corr"]),
    "B no buffer": ("2000-01-01", ["--no-buffer"]),
    "C capacity $1B": ("2000-01-01", ["--capacity", "--aum", "1e9"]),
    # annual signals are year-ends: 1999-12-31 is the first one traded in 2000
    "A annual": ("1999-12-01", ["--frequency", "annual"]),
}


def main() -> None:
    scripts = Path(__file__).parent
    path = Registry(get_settings().data_dir / "backtests").trials_path
    for label, (start, extra) in VARIANTS.items():
        done = set(pd.read_csv(path)["label"]) if path.exists() else set()
        if label in done:
            print(f"=== {label}: already recorded, skipped", flush=True)
            continue
        print(f"=== {label}", flush=True)
        subprocess.run([sys.executable, scripts / "run_backtest.py", "--source", "wrds", "--start", start,
                        "--end", END, "--label", label, *extra], check=True)
        subprocess.run([sys.executable, scripts / "cost_check.py"], check=True)


if __name__ == "__main__":
    main()
