"""Check that the Alpaca PAPER account in .env is reachable. Places no orders."""

from __future__ import annotations

import sys

from alpaca.trading.client import TradingClient

from factorlab.config import get_settings


def main() -> int:
    s = get_settings()
    if not s.alpaca_paper:
        print("ALPACA_PAPER is not true. This project only runs against paper accounts.")
        return 1
    if not (s.alpaca_api_key and s.alpaca_secret_key):
        print("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (paper keys).")
        return 1

    client = TradingClient(s.alpaca_api_key, s.alpaca_secret_key, paper=True)
    account = client.get_account()
    clock = client.get_clock()
    positions = client.get_all_positions()

    print(f"Account status : {account.status}")
    print(f"Equity         : {float(account.equity):,.2f} {account.currency}")
    print(f"Cash           : {float(account.cash):,.2f}")
    print(f"Buying power   : {float(account.buying_power):,.2f}")
    print(f"Open positions : {len(positions)}")
    print(f"Market open    : {clock.is_open} (next open {clock.next_open})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
