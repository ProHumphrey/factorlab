"""Connect to WRDS's PostgreSQL server and run queries into DataFrames.

Uses psycopg directly (install with `uv sync --extra wrds`). The password is never
read from .env: libpq reads it from your pgpass file if you created one, otherwise
you're prompted in the terminal. WRDS also sends a Duo push to approve the login.
"""

from __future__ import annotations

import datetime as dt
import decimal
import getpass
import os

import pandas as pd

from .schema import TABLES, TableSpec, split_name

HOST = "wrds-pgdata.wharton.upenn.edu"
PORT = 9737
DBNAME = "wrds"


class WrdsConnection:
    def __init__(self, conn):
        self._conn = conn

    @classmethod
    def connect(cls, username: str | None = None) -> "WrdsConnection":
        try:
            import psycopg  # optional dependency
        except ImportError:
            raise SystemExit("the WRDS driver isn't installed: run  uv sync --extra wrds") from None

        username = username or os.getenv("WRDS_USERNAME")
        if not username:
            raise RuntimeError("set WRDS_USERNAME in .env (your WRDS username, not a secret)")
        params = dict(host=HOST, port=PORT, dbname=DBNAME, user=username,
                      sslmode="require", connect_timeout=60)
        try:
            conn = psycopg.connect(**params)
        except psycopg.OperationalError as e:
            if "password" not in str(e).lower():
                raise
            conn = psycopg.connect(**params, password=getpass.getpass(f"WRDS password for {username}: "))
        conn.read_only = True
        return cls(conn)

    def query(self, sql: str, params: tuple | dict | None = None) -> pd.DataFrame:
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            columns = [c.name for c in cur.description]
            return normalise(pd.DataFrame(cur.fetchall(), columns=columns))

    def columns(self, qualified: str) -> set[str] | None:
        """Column names of a table/view, or None if it doesn't exist or isn't visible."""
        schema, table = split_name(qualified)
        df = self.query(
            "select column_name from information_schema.columns "
            "where table_schema = %s and table_name = %s",
            (schema, table),
        )
        return set(df["column_name"]) if not df.empty else None

    def close(self) -> None:
        self._conn.close()


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Postgres types -> pandas: dates to datetime64, Decimals to float."""
    for col in df.columns:
        sample = df[col].dropna()
        if sample.empty:
            continue
        first = sample.iloc[0]
        if isinstance(first, (dt.date, dt.datetime)) and not isinstance(first, dt.time):
            df[col] = pd.to_datetime(df[col])
        elif isinstance(first, decimal.Decimal):
            df[col] = pd.to_numeric(df[col].astype(float))
    return df


def resolve_table(conn, spec: TableSpec) -> tuple[str | None, dict[str, set[str]]]:
    """First candidate with every required column; also returns what each lacked."""
    missing: dict[str, set[str]] = {}
    for name in spec.candidates:
        cols = conn.columns(name)
        if cols is None:
            missing[name] = {"<table not found or no access>"}
            continue
        lacking = set(spec.columns) - cols
        if not lacking:
            return name, missing
        missing[name] = lacking
    return None, missing


def resolve_all(conn) -> tuple[dict[str, str], dict[str, dict[str, set[str]]]]:
    resolved, problems = {}, {}
    for logical, spec in TABLES.items():
        name, missing = resolve_table(conn, spec)
        if name:
            resolved[logical] = name
        else:
            problems[logical] = missing
    return resolved, problems
