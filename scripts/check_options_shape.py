#!/usr/bin/env python3
"""Show the real shape of the Public.com option data for one ticker. Read-only.

Run it from the repo root in market hours: python scripts/check_options_shape.py AAPL
It prints no token and no account number. It stores nothing.
"""

import asyncio
import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo

from public_api_sdk import OptionChainRequest, OptionExpirationsRequest

from investment_monitor.collectors.options import (
    OptionsCollector,
    _equity,
    select_expirations,
    summarize,
)
from investment_monitor.config import get_settings
from investment_monitor.robo.broker import PublicBroker
from investment_monitor.robo.config import RoboConfig


def main(ticker: str) -> None:
    settings = get_settings()
    account_id = RoboConfig.from_yaml(settings.config_dir / "robo.yaml").account_id
    token, url = settings.public_api_token, settings.public_api_base_url
    if not account_id:
        account_id = PublicBroker(token, base_url=url).list_accounts()[0]["account_id"]
    client = PublicBroker(token, account_id=account_id, base_url=url).client
    today = datetime.now(ZoneInfo("America/New_York")).date()

    stock = client.get_quotes([_equity(ticker)])[0]
    price = float(stock.last)
    print(f"{ticker} last={price} at {stock.last_timestamp}")
    listed = client.get_option_expirations(OptionExpirationsRequest(instrument=_equity(ticker)))
    chosen = select_expirations([date.fromisoformat(e) for e in listed.expirations], today)
    print(f"{len(listed.expirations)} expirations, selected: {[str(e) for e in chosen]}")

    nearest = min(chosen, key=lambda e: abs((e - today).days - 30))
    chain = client.get_option_chain(
        OptionChainRequest(instrument=_equity(ticker), expiration_date=str(nearest))
    )
    atm = []
    for side, quotes in (("calls", chain.calls), ("puts", chain.puts)):
        greeks = [q.option_details.greeks for q in quotes if q.option_details]
        print(
            f"{nearest} {side}: {len(quotes)} contracts, missing:"
            f" volume={sum(q.volume is None for q in quotes)}"
            f" open_interest={sum(q.open_interest is None for q in quotes)}"
            f" iv={len(quotes) - sum(bool(g and g.implied_volatility) for g in greeks)}"
            f" gamma={len(quotes) - sum(bool(g and g.gamma is not None) for g in greeks)}"
        )
        priced = [q for q in quotes if q.option_details]
        atm.append(min(priced, key=lambda q: abs(float(q.option_details.strike_price) - price)))
        print(atm[-1].model_dump_json(indent=1, exclude_none=True))
    # Straddle / (0.8 x price x sqrt(T)) approximates the IV as a fraction. Compare the units.
    mids = [q.option_details.mid_price for q in atm]
    if all(mids):
        years = (nearest - today).days / 365
        print(f"IV from the straddle, as a fraction: {float(sum(mids)) / (0.8 * price * years**0.5):.3f}")

    contracts = asyncio.run(OptionsCollector(None, settings, client).contracts(ticker, today))
    print("Summary:", summarize(contracts, price, today))


if __name__ == "__main__":
    try:
        main(sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL")
    except Exception as exc:  # noqa: BLE001 - the text of an SDK error can contain the account
        sys.exit(f"FAILED: {type(exc).__name__} {getattr(exc, 'status_code', '') or ''}")
