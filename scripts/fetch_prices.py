"""Download daily prices from Alpaca (raw, split-adjusted, total-return adjusted)."""

from __future__ import annotations

import argparse

import pandas as pd
from alpaca.data.enums import DataFeed

from factorlab.config import get_settings
from factorlab.edgar import EdgarClient
from factorlab.edgar.universe import fetch_universe
from factorlab.prices.alpaca_bars import fetch_daily_prices, make_data_client
from factorlab.prices.store import save_prices


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tickers", nargs="*", help="e.g. AAPL MSFT; omit with --all")
    p.add_argument("--all", action="store_true", help="every NYSE/Nasdaq ticker in the SEC map")
    p.add_argument("--start", default="2016-01-01", help="Alpaca history begins in 2016")
    p.add_argument("--end", default=None, help="default: yesterday")
    p.add_argument("--feed", default="sip", choices=["sip", "iex"])
    args = p.parse_args()

    s = get_settings()
    if args.all:
        path = s.reference_dir / "tickers.parquet"
        universe = pd.read_parquet(path) if path.exists() else fetch_universe(EdgarClient(), path)
        tickers = universe["ticker"].tolist()
    elif args.tickers:
        tickers = args.tickers
    else:
        p.error("give tickers or --all")

    client = make_data_client(s)
    total = 0
    for batch in fetch_daily_prices(client, tickers, args.start, args.end, DataFeed(args.feed)):
        total += save_prices(batch, s.prices_dir)
        print(f"{total:,} tickers saved")
    print(f"done: {total:,}/{len(set(tickers)):,} tickers had bars -> {s.prices_dir}")


if __name__ == "__main__":
    main()
