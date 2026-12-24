"""Collector for the FINRA daily short sale volume.

The source is the FINRA Query API dataset ``otcMarket/regShoDaily``. It has one row for
each symbol and reporting facility, and it keeps the last 12 months. The collector adds
the facilities together, and stores the universe members only.

CAUTION: This is not full market volume. It is off-exchange volume that is reported to
FINRA facilities only. It is also not short interest. It is short SALE volume for one
day, and it includes the hedges of market makers.
"""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy import insert

from ..robo.market_hours import is_trading_day
from ..storage import get_universe_tickers
from ..storage.short_volume import ShortVolume, stored_trade_dates
from .base import CollectorResult
from .finra import FinraCollector

DATASET = "group/otcMarket/name/regShoDaily"
_SYMBOL = "securitiesInformationProcessorSymbolIdentifier"
_VOLUMES = {
    "short_volume": "shortParQuantity",
    "short_exempt_volume": "shortExemptParQuantity",
    "total_volume": "totalParQuantity",
}
# The three trade reporting facilities have data on each trading day. A day without one
# of them is not fully loaded. The other facilities (ADF, ORF) can be absent.
_REQUIRED_MARKETS = {"Q", "N", "B"}
# The FINRA documents do not give the share class separator of this dataset. The compact
# form is last, because "BRKB" can also be the symbol of a different security.
_SEPARATORS = ("/", ".", "-", " ", "")

_ET = ZoneInfo("America/New_York")
# FINRA posts the equivalent files "no later than 6:00:00pm ET" on the trade date.
_POSTED_BY = time(18, 0)


def derive_published_at(trade_date: date) -> datetime:
    """DERIVE the publication time: midnight US Eastern at the end of the trade date.

    The source does not contain this time. The FINRA deadline for the equivalent files is
    18:00. FINRA gives no time for the API, so this value is six hours later. The result
    is naive UTC.
    """
    midnight = datetime.combine(trade_date + timedelta(days=1), time(0), tzinfo=_ET)
    return midnight.astimezone(timezone.utc).replace(tzinfo=None)


def trade_dates(today: date, days_back: int) -> list[date]:
    """Return the last ``days_back`` completed trading days, and today if it is one."""
    dates = [today] if is_trading_day(today) else []
    day = today
    earlier = 0
    while earlier < days_back:
        day -= timedelta(days=1)
        if is_trading_day(day):
            dates.append(day)
            earlier += 1
    return dates


def sum_facilities(rows: list[dict], universe: list[str]) -> dict[str, dict[str, float]]:
    """Add the volumes of all facilities, for each universe ticker that has a row."""
    by_symbol: dict[str, dict[str, float]] = {}
    for row in rows:
        totals = by_symbol.setdefault(row[_SYMBOL], dict.fromkeys(_VOLUMES, 0.0))
        for column, field in _VOLUMES.items():
            totals[column] += float(row[field])

    by_ticker = {}
    for ticker in universe:
        for separator in _SEPARATORS:
            symbol = ticker.replace("-", separator)
            if symbol in by_symbol:
                by_ticker[ticker] = by_symbol[symbol]
                break
    return by_ticker


class ShortVolumeCollector(FinraCollector):
    """Store the daily FINRA short sale volume of each universe member."""

    name = "short_volume"

    async def collect_all(self, *, days_back: int = 5) -> CollectorResult:
        """Store each of the last ``days_back`` trading days, and today, if not stored.

        The default repairs a gap of one week. Use 25 for the first run, because the
        average needs 20 days. A stored day is not downloaded again: the FINRA usage
        guidelines ask for this, and the history keeps the values known at the time.
        """
        started_at = datetime.now()
        now = datetime.now(_ET)
        today = now.date()
        records = 0
        errors: list[str] = []
        try:
            universe = get_universe_tickers(self.session)
            stored = stored_trade_dates(self.session)
            self.session.commit()  # do not hold a read transaction during the downloads
            if not universe:
                raise ValueError("the universe is empty; run the universe job first")
            async with self._connect() as client:
                for day in trade_dates(today, days_back):
                    if day in stored or (day == today and now.time() < _POSTED_BY):
                        continue
                    rows = await self._fetch_date(
                        client, DATASET, "tradeReportDate", day,
                        [_SYMBOL, "reportingFacilityCode"],
                    )
                    markets = {row["marketCode"] for row in rows}
                    if markets >= _REQUIRED_MARKETS:
                        records += self._store(rows, day, universe)
                    elif day == today:
                        logger.info(f"{self.name}: {day} is not published yet")
                    else:
                        errors.append(f"{day} is missing or incomplete: {sorted(markets)}")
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

    def _store(self, rows: list[dict], day: date, universe: list[str]) -> int:
        """Store the universe members of one day, and return the number of rows."""
        volumes = sum_facilities(rows, universe)
        if not volumes:
            raise ValueError(f"{day} has no universe member; the symbol format changed")
        published_at = derive_published_at(day)
        self.session.execute(insert(ShortVolume), [
            {"ticker": ticker, "trade_date": day, "published_at": published_at, **totals}
            for ticker, totals in volumes.items()
        ])
        self.session.commit()
        missing = [t for t in universe if t not in volumes]
        logger.info(f"{self.name}: {day}: {len(volumes)} stored, not in the data: {missing}")
        return len(volumes)

    async def collect(self, tickers: list[str]) -> CollectorResult:
        """The source is market-wide, so the ticker list has no effect."""
        return await self.collect_all()

    async def collect_single(self, ticker: str) -> int:
        """The source has no per-ticker collection."""
        return 0
