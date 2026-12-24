"""Collector for FINRA consolidated short INTEREST (open positions, two times a month).

The source is the FINRA Query API dataset ``otcMarket/consolidatedShortInterest``. It
contains exchange-listed and OTC securities. See ``finra.py`` for the access rules.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import httpx
from loguru import logger
from sqlalchemy import insert

from ..robo.market_hours import is_trading_day
from ..storage.short_interest_models import ShortInterest, stored_settlement_dates
from .base import CollectorResult
from .finra import API_URL, FinraCollector

DATASET = "group/otcMarket/name/consolidatedShortInterest"

PUBLICATION_LAG_DAYS = 7
DAYS_TO_COVER_PLACEHOLDER = 999.99
# The newest period is at most about 30 days old before FINRA publishes the next one.
MAX_PERIOD_AGE = timedelta(days=35)


def derive_publication_date(settlement_date: date) -> date:
    """DERIVE the publication date: the 7th business day after the settlement date.

    The source does not contain this date. The rule is from the FINRA short interest
    page. NYSE holidays are not business days. An unscheduled market closure is not known
    here. If FINRA publishes faster in the future, the derived date is late.
    """
    day = settlement_date
    business_days = 0
    while business_days < PUBLICATION_LAG_DAYS:
        day += timedelta(days=1)
        business_days += is_trading_day(day)
    return day


def parse_row(row: dict) -> dict:
    """Convert one API row to ``ShortInterest`` columns. Raise if a field is absent."""
    settlement_date = date.fromisoformat(row["settlementDate"])
    days_to_cover = float(row["daysToCoverQuantity"])
    return {
        "symbol": row["symbolCode"],
        "settlement_date": settlement_date,
        "publication_date": derive_publication_date(settlement_date),
        "shares_short": int(row["currentShortPositionQuantity"]),
        "previous_shares_short": int(row["previousShortPositionQuantity"]),
        "avg_daily_volume": int(row["averageDailyVolumeQuantity"]),
        "days_to_cover": None if days_to_cover >= DAYS_TO_COVER_PLACEHOLDER else days_to_cover,
        "market_class": row["marketClassCode"],
        "split_in_period": row["stockSplitFlag"] == "S",
        "previous_revised": row["revisionFlag"] == "R",
    }


class ShortInterestCollector(FinraCollector):
    """Market-wide short interest from the FINRA Query API."""

    name = "short_interest"

    async def collect_all(self, *, periods: int = 2) -> CollectorResult:
        """Store each of the newest ``periods`` settlement dates that is not stored.

        A stored period does not change. FINRA puts a revision in the
        ``previous_shares_short`` of the next period, so the history keeps the values
        that were known at the time.
        """
        started_at = datetime.now()
        records = 0
        errors: list[str] = []
        try:
            async with self._connect() as client:
                published = await self._settlement_dates(client)
                if date.today() - published[0] > MAX_PERIOD_AGE:
                    errors.append(f"the newest period is stale: {published[0]}")
                stored = stored_settlement_dates(self.session)
                for settlement_date in published[:periods]:
                    if settlement_date in stored:
                        continue
                    rows = await self._fetch_period(client, settlement_date)
                    self.session.execute(insert(ShortInterest), rows)
                    self.session.commit()
                    records += len(rows)
        except Exception as e:  # noqa: BLE001 - report the failure, do not stop the daily run
            self.session.rollback()
            cause = e.__cause__ or e
            errors.append(f"{type(cause).__name__}: {cause}")

        for error in errors:
            logger.error(f"{self.name}: {error}")
        return CollectorResult(
            collector_name=self.name,
            success=not errors,
            records_collected=records,
            errors=errors,
            started_at=started_at,
            finished_at=datetime.now(),
        )

    async def _settlement_dates(self, client: httpx.AsyncClient) -> list[date]:
        """The published settlement dates, newest first."""
        response = await self._request(client, "GET", f"{API_URL}/partitions/{DATASET}")
        dates = [
            date.fromisoformat(p["partitions"][0])
            for p in response.json()["availablePartitions"]
        ]
        if not dates:
            raise ValueError("FINRA lists no settlement dates")
        return sorted(dates, reverse=True)

    async def _fetch_period(
        self, client: httpx.AsyncClient, settlement_date: date
    ) -> list[dict]:
        """All rows of one published period. Raise if there are none."""
        rows = await self._fetch_date(
            client, DATASET, "settlementDate", settlement_date, ["symbolCode"]
        )
        if not rows:
            raise ValueError(f"incomplete period {settlement_date}: FINRA reports no rows")
        return [parse_row(row) for row in rows]

    async def collect(self, tickers: list[str]) -> CollectorResult:
        """The source is market-wide, so the ticker list has no effect."""
        return await self.collect_all()

    async def collect_single(self, ticker: str) -> int:
        """The source has no per-ticker collection."""
        return 0
