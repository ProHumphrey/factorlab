"""Check WRDS access: connect, find every table the project needs, run tiny sample queries.

Run this first once your WRDS account is approved:
    uv sync --extra wrds
    uv run python scripts/wrds_check.py

Needs WRDS_USERNAME in .env. You'll be asked for your password (unless you've set
up a pgpass file) and get a Duo push to approve. Nothing is downloaded or saved
except the list of resolved table names.
"""

from __future__ import annotations

import json

from factorlab.config import get_settings
from factorlab.wrds.connection import WrdsConnection, resolve_all
from factorlab.wrds.schema import TABLES

SAMPLES = {
    # Apple: permno 14593, gvkey 001690, I/B/E/S ticker AAPL
    "crsp_daily": "select date, prc, vol, ret, shrout from {t} where permno = 14593 "
                  "and date between '2010-01-04' and '2010-01-08' order by date",
    "comp_fundq": "select datadate, fqtr, niq, oancfy, atq from {t} where gvkey = '001690' "
                  "and datadate between '2010-01-01' and '2010-12-31' and indfmt = 'INDL' "
                  "and datafmt = 'STD' and popsrc = 'D' and consol = 'C' order by datadate",
    "ibes_actuals": "select pends, anndats, anntims, value from {t} where ticker = 'AAPL' "
                    "and measure = 'EPS' and pdicity = 'QTR' and anndats between "
                    "'2010-01-01' and '2010-12-31' order by anndats",
}


def main() -> None:
    s = get_settings()
    conn = WrdsConnection.connect()
    print("connected\n")
    resolved, problems = resolve_all(conn)
    for logical, spec in TABLES.items():
        if logical in resolved:
            print(f"  ok       {logical:<15} {resolved[logical]}")
        else:
            tag = "optional" if spec.optional else "MISSING "
            print(f"  {tag} {logical:<15} {spec.description}")
            for name, lacking in problems[logical].items():
                print(f"             {name}: lacks {', '.join(sorted(lacking))}")

    for logical, sql in SAMPLES.items():
        if logical in resolved:
            print(f"\nsample from {resolved[logical]}:")
            print(conn.query(sql.format(t=resolved[logical])).to_string(index=False))
    conn.close()

    s.wrds_dir.mkdir(parents=True, exist_ok=True)
    (s.wrds_dir / "tables.json").write_text(json.dumps(resolved, indent=2))
    required_missing = [k for k in problems if not TABLES[k].optional]
    if required_missing:
        print(f"\n{len(required_missing)} required table(s) not found: fix the names in "
              "src/factorlab/wrds/schema.py, or check your subscriptions on wrds-www.wharton.upenn.edu")
    else:
        print("\nall required tables found: run scripts/fetch_wrds.py next")


if __name__ == "__main__":
    main()
