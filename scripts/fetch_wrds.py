"""Download CRSP, Compustat and I/B/E/S extracts for the backtest into DATA_DIR/wrds.

Resumable: years already downloaded are skipped (except the last one). Run
wrds_check.py first. Licensed data: it stays on this machine, never in git.

    uv run python scripts/fetch_wrds.py                     # 1995-2025, everything
    uv run python scripts/fetch_wrds.py --only crsp_names ccm_link
"""

from __future__ import annotations

import argparse

from factorlab.config import get_settings
from factorlab.wrds.connection import WrdsConnection, resolve_all
from factorlab.wrds.download import DATASETS, download
from factorlab.wrds.schema import TABLES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start-year", type=int, default=1995,
                   help="first year (default 1995: 2000 needs ~4 years of history)")
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument("--only", nargs="+", choices=sorted(DATASETS))
    p.add_argument("--refresh", action="store_true", help="re-download files already on disk")
    args = p.parse_args()

    s = get_settings()
    conn = WrdsConnection.connect()
    tables, problems = resolve_all(conn)
    missing = [k for k in problems if not TABLES[k].optional]
    if missing:
        raise SystemExit(f"tables not found: {', '.join(missing)}; run scripts/wrds_check.py")
    written = download(conn, s.wrds_dir, tables, args.start_year, args.end_year,
                       args.only, args.refresh)
    conn.close()
    print(f"\ndone: {sum(written.values()):,} rows -> {s.wrds_dir}")


if __name__ == "__main__":
    main()
