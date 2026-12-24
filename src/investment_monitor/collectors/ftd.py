"""Collector for SEC fails-to-deliver data (two ZIP files per month).

The SEC page lists each file. The collector reads the links from that page, because the
folder and the file suffix changed over time. A file that is not published has no link,
so a late publication is not a failure.

The collector stores only the tickers of the current universe. The app buys only these
names, and a full file has about 57,000 rows.
"""

import calendar
import io
import re
import zipfile
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import httpx
from loguru import logger

from ..storage import get_universe_tickers
from ..storage.ftd_models import insert_fails
from .base import BaseCollector, CollectorResult

PAGE_URL = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"
EASTERN = ZoneInfo("America/New_York")

_LINK_RE = re.compile(r'href="([^"]*/cnsfails(\d{6}[ab])(?:_\d+)?\.zip)"')
_TRAILER_RE = re.compile(r"^Trailer record count\s+(\d+)", re.MULTILINE)
_HEADER = "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE"


def parse_file_links(html: str) -> list[tuple[str, str]]:
    """Return ``(period, url)`` for each half-month file on the page, newest first.

    A period is the year, the month and the half, for example ``202611b``.
    """
    links = {period: urljoin(PAGE_URL, href) for href, period in _LINK_RE.findall(html)}
    return sorted(links.items(), reverse=True)


def public_date_of(period: str, last_modified: str | None, today: date) -> date:
    """Return the US Eastern date on which a file became public.

    The source is the ``Last-Modified`` header of the file. If the SEC replaces a file,
    the header gives the later date, which is safe for a backtest.

    If there is no header, the date is DERIVED from the SEC schedule: the end of the
    month for the first half, and the 15th of the next month for the second half. The SEC
    does not guarantee these dates, so the function adds 7 days. The result is never
    later than ``today``, because a file that the collector can read is public.
    """
    if last_modified:
        return parsedate_to_datetime(last_modified).astimezone(EASTERN).date()
    year, month = int(period[:4]), int(period[4:6])
    month_end = date(year, month, calendar.monthrange(year, month)[1])
    scheduled = month_end if period.endswith("a") else month_end + timedelta(days=15)
    return min(scheduled + timedelta(days=7), today)


def parse_fails(text: str, tickers: list[str], public_date: date) -> list[dict]:
    """Return the table rows for ``tickers``. Raise ``ValueError`` if the format changed.

    The SEC symbol has no share-class separator (``BRKB``), so the match removes the
    hyphen from the app ticker (``BRK-B``). The trailer gives the record count, and the
    function uses it to find a file that is not complete.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != _HEADER:
        raise ValueError(f"unexpected header: {lines[0][:100] if lines else 'empty file'}")
    trailer = _TRAILER_RE.search(text)
    records = [line.split("|") for line in lines[1:] if "|" in line]
    if not trailer or int(trailer.group(1)) != len(records):
        raise ValueError(
            f"{len(records)} records do not agree with the trailer: "
            f"{trailer.group(0) if trailer else 'no trailer'}"
        )

    by_symbol = {t.replace("-", ""): t for t in tickers}
    rows: dict[tuple[str, date], dict] = {}
    for settled, _cusip, symbol, quantity, *_description, price in records:
        ticker = by_symbol.get(symbol.strip())
        if ticker is None:
            continue
        row = {
            "ticker": ticker,
            "settlement_date": datetime.strptime(settled, "%Y%m%d").date(),
            "quantity": int(quantity),
            "price": float(price) if price.strip() not in ("", ".") else None,
            "public_date": public_date,
        }
        # After a CUSIP change, one symbol can have two rows for a day. The share units
        # can be different (a reverse split), so keep the larger balance. Do not add them.
        key = (ticker, row["settlement_date"])
        if key not in rows or row["quantity"] > rows[key]["quantity"]:
            rows[key] = row
    return list(rows.values())


class FailsToDeliverCollector(BaseCollector):
    """Collect the newest SEC fails-to-deliver files for the current universe."""

    name = "fails_to_deliver"
    rate_limit_calls = 1  # The SEC limit is 10 requests per second.
    rate_limit_period = 1
    max_retries = 2

    @property
    def _user_agent(self) -> str:
        """The SEC refuses an agent that has no contact."""
        contact = (self.config.sec_contact_email or "").strip() or "contact@financewatchdog.app"
        return f"FinanceWatchdog/1.0 ({contact})"

    async def collect_all(self, *, files: int = 2) -> CollectorResult:
        """Collect the newest ``files`` files. Use a larger number for a backfill.

        Each run reads the files again. This adds the rows of a ticker that joined the
        universe after the last run, and it makes no duplicate rows.
        """
        started_at = datetime.now()
        records = 0
        errors: list[str] = []

        async with httpx.AsyncClient(
            headers={"User-Agent": self._user_agent}, timeout=60.0, follow_redirects=True
        ) as client:
            try:
                tickers = get_universe_tickers(self.session)
                if not tickers:
                    raise ValueError("the universe is empty; run the universe collector first")
                links = parse_file_links((await self._get(client, PAGE_URL)).text)
                if not links:
                    raise ValueError("the SEC page has no fails-to-deliver links")
            except Exception as e:  # noqa: BLE001 - reported in the result
                links = []
                errors.append(self._describe("file list", e))

            for period, url in links[:files]:
                try:
                    records += await self._collect_file(client, period, url, tickers)
                    self.session.commit()
                except Exception as e:  # noqa: BLE001 - one bad file must not stop the others
                    self.session.rollback()
                    errors.append(self._describe(period, e))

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

    async def _collect_file(
        self, client: httpx.AsyncClient, period: str, url: str, tickers: list[str]
    ) -> int:
        """Download, parse and store one file. Return the number of new rows."""
        response = await self._get(client, url)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            # latin-1 accepts all bytes. Only the description, which is not used, can
            # contain characters that are not ASCII.
            text = archive.read(archive.namelist()[0]).decode("latin-1")
        public = public_date_of(
            period, response.headers.get("Last-Modified"), datetime.now(EASTERN).date()
        )
        rows = parse_fails(text, tickers, public)
        if not rows:
            raise ValueError("no universe ticker is in the file")
        new = insert_fails(self.session, rows)
        logger.info(
            f"{self.name}: {period} public {public}: {len(rows)} rows for "
            f"{len({r['ticker'] for r in rows})} of {len(tickers)} tickers, {new} new"
        )
        return new

    async def _get(self, client: httpx.AsyncClient, url: str) -> httpx.Response:
        """GET with the rate limit and retries."""

        async def fetch() -> httpx.Response:
            response = await client.get(url)
            response.raise_for_status()
            return response

        return await self._retry_with_backoff(fetch)

    @staticmethod
    def _describe(what: str, error: Exception) -> str:
        """Name the cause, because the retry error hides it."""
        return f"{what}: {error.__cause__ or error}"

    async def collect(self, tickers: list[str]) -> CollectorResult:
        """The files are market-wide, so this is the same as :meth:`collect_all`."""
        return await self.collect_all()

    async def collect_single(self, ticker: str) -> int:
        """The SEC has no file for one ticker."""
        logger.debug(f"{self.name}: collect_single({ticker}) is a no-op")
        return 0
