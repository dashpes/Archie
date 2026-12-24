"""Check the FINRA collectors against the real API, with a temporary database.

Set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET in the environment first. The script does
not print them. It does not touch the application database.
"""

import asyncio
import os
import tempfile
from pathlib import Path

from sqlalchemy import func, select

from investment_monitor.collectors.short_interest import ShortInterestCollector
from investment_monitor.collectors.short_volume import ShortVolumeCollector
from investment_monitor.config import Settings
from investment_monitor.storage import StockCandidate, get_session, init_db
from investment_monitor.storage.short_interest_models import ShortInterest
from investment_monitor.storage.short_volume import ShortVolume

TICKERS = ("AAPL", "NVDA", "BRK-B", "BF-B")


async def main() -> None:
    credential = {
        "client_id": os.environ.get("FINRA_CLIENT_ID", ""),
        "client_secret": os.environ.get("FINRA_CLIENT_SECRET", ""),
    }
    with get_session() as session:
        session.add_all(
            StockCandidate(ticker=t, discovery_source="check", in_universe=True) for t in TICKERS
        )
        session.commit()
        volume = ShortVolumeCollector(session, Settings(), **credential)
        result = await volume.collect_all(days_back=2)
        print(result, result.errors)
        for row in session.scalars(select(ShortVolume).order_by(ShortVolume.trade_date)):
            ratio = row.short_volume / row.total_volume
            print(f"  {row.trade_date} {row.ticker:6} total={row.total_volume:.0f} {ratio:.4f}")

        interest = ShortInterestCollector(session, Settings(), **credential)
        result = await interest.collect_all(periods=1)
        print(result, result.errors)
        print("  symbols:", session.scalar(select(func.count()).select_from(ShortInterest)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        init_db(Path(directory) / "check.db")
        asyncio.run(main())
