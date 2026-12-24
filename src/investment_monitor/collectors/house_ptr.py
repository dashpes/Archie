"""Collector for US House stock trades from Periodic Transaction Reports (PTRs).

The Clerk of the House publishes a ZIP index of each year's filings and one PDF
for each PTR. An electronic PTR has a text layer. A paper PTR is a scan, so this
collector counts it and does not read it.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import httpx
from loguru import logger
from pypdf import PdfReader
from sqlalchemy import select

from ..storage import CongressionalTrade
from .base import CollectorResult
from .congress import CongressTradesCollector

_BASE_URL = "https://disclosures-clerk.house.gov/public_disc"

# The Clerk gives an electronic filing an 8-digit DocID and a paper filing a 7-digit one.
_ELECTRONIC_ID_DIGITS = 8

_TYPE_NAMES = {
    "P": "Purchase", "S": "Sale", "S (partial)": "Sale (partial)", "E": "Exchange",
}

# The table heading repeats on each page, also in the middle of a row.
_TABLE_HEADING = (
    "ID Owner Asset Transaction\nType\nDate Notification\nDate\n"
    "Amount Cap.\nGains >\n$200?\n"
)
_TABLE_END = "* For the complete list of asset type abbreviations"
_FILING_ID_RE = re.compile(r"^Filing ID #\d+\n", re.MULTILINE)
# Small capitals have no text: "Filing Status: New" is "F S: New" after the nulls are
# removed. Each row has one such line, so it closes the row.
_STATUS_RE = re.compile(r"^F S: *(.*)\n", re.MULTILINE)
# Location, subholding, description and comment lines. They follow the status line.
_DETAIL_RE = re.compile(r"^(?:S O|L|D|C):.*\n", re.MULTILINE)
_DATE = r"\d{2}/\d{2}/\d{4}"
_TRANSACTION_RE = re.compile(
    rf"(?:^| )(P|S \(partial\)|S|E) ({_DATE}) {_DATE} "
    r"((?:Spouse/DC )?Over(?: \$[\d,]+)?|\$[\d,.]+(?: -(?: \$[\d,]+)?)?)"
)
_TITLES = frozenset({"mr", "mrs", "ms", "dr"})
_ASSET_CODE_RE = re.compile(r"\[([A-Z0-9]{2})\]")
_STOCK_TICKER_RE = re.compile(r"\(([A-Z0-9.$/-]{1,10})\) ?\[ST\]")
_ROW_PREFIX_RE = re.compile(r"^(?:\d{6,} )?(?:(?:SP|JT|DC) )?")


@dataclass(frozen=True)
class HouseFiling:
    """One PTR from the yearly index."""

    doc_id: str
    representative: str
    filed: date
    year: int

    @property
    def url(self) -> str:
        return f"{_BASE_URL}/ptr-pdfs/{self.year}/{self.doc_id}.pdf"

    @property
    def is_electronic(self) -> bool:
        return len(self.doc_id) == _ELECTRONIC_ID_DIGITS


def politician_name(first: str, last: str) -> str:
    """Join a name without the title and the middle initials.

    One member can file as "John McGuire" and as "John J Mr McGuire". Confluence
    counts distinct names, so the two forms must give one name.
    """
    given, *middle = first.split()
    middle = [w for w in middle if len(w.strip(".")) > 1 and w.strip(".").lower() not in _TITLES]
    return " ".join([given, *middle, *last.split()])


def parse_index(zip_bytes: bytes, year: int) -> list[HouseFiling]:
    """Read the PTR entries (FilingType P) from a yearly index ZIP."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        root = ET.fromstring(archive.read(f"{year}FD.xml"))
    filings = []
    for member in root.iter("Member"):
        if member.findtext("FilingType") != "P":
            continue
        filings.append(HouseFiling(
            doc_id=member.findtext("DocID"),
            representative=politician_name(member.findtext("First"), member.findtext("Last")),
            filed=datetime.strptime(member.findtext("FilingDate"), "%m/%d/%Y").date(),
            year=year,
        ))
    return filings


def extract_text(pdf_bytes: bytes) -> str:
    """Return the text layer of a PDF."""
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf_bytes)).pages)


def parse_ptr_text(text: str) -> list[dict]:
    """Return the stock rows of an electronic PTR, in the shape of ``parse_trade``.

    Only asset code [ST] is a stock. Options, bonds and funds have other codes, and
    an option can show the ticker of its stock. A row with status Deleted is not a
    trade. Raise ValueError if a row does not have the known format, because a
    partial read of a filing looks the same as a complete one.
    """
    text = text.replace("\x00", "")
    if _TABLE_HEADING not in text or _TABLE_END not in text:
        raise ValueError("transaction table not found")
    table = text[text.index(_TABLE_HEADING):text.index(_TABLE_END)]
    table = _FILING_ID_RE.sub("", table.replace(_TABLE_HEADING, ""))

    # split() on one group gives: row, status, row, status, ..., remainder.
    parts = _STATUS_RE.split(table)
    remainder = _DETAIL_RE.sub("", parts[-1])
    if len(parts) == 1 or _TRANSACTION_RE.search(" ".join(remainder.split("\n"))):
        raise ValueError("transaction row without a filing status")

    trades = []
    for raw_row, status in zip(parts[0::2], parts[1::2]):
        row = " ".join(_DETAIL_RE.sub("", raw_row).split())
        transactions = list(_TRANSACTION_RE.finditer(row))
        codes = _ASSET_CODE_RE.findall(row)
        if len(transactions) != 1 or not codes:
            raise ValueError(f"unknown row format: {row[:200]!r}")
        if codes[-1] != "ST" or status.strip() == "Deleted":
            continue

        # A page break can put the end of the asset name after the transaction.
        found = transactions[0]
        kind, traded, amount = found.groups()
        asset = f"{row[:found.start()]} {row[found.end():].strip()}".strip()
        if amount.endswith(("-", "Over")):
            upper = re.search(r"\$[\d,]+$", asset)
            if not upper:
                raise ValueError(f"incomplete amount: {row[:200]!r}")
            amount = f"{amount} {upper.group()}"
            asset = asset[:upper.start()].strip()
        elif "-" not in amount and "Over" not in amount:
            # Some filers give an exact amount. Readers of amount_range expect whole dollars.
            amount = f"${float(amount.strip('$').replace(',', '')):,.0f}"

        ticker = _STOCK_TICKER_RE.search(asset)
        if not ticker:
            logger.debug(f"house_trades: stock row without a ticker: {asset[:120]}")
            continue
        trades.append({
            "transaction_date": traded,
            "ticker": ticker.group(1),
            "asset_description": _ROW_PREFIX_RE.sub("", asset),
            "type": _TYPE_NAMES[kind],
            "amount": amount,
        })
    return trades


class HouseTradesCollector(CongressTradesCollector):
    """Save House stock trades as CongressionalTrade records (chamber "House")."""

    name = "house_trades"
    rate_limit_calls = 2
    rate_limit_period = 1

    async def collect_all(self, *, days_back: int = 14) -> CollectorResult:
        """Save the stock trades from all PTRs filed in the last ``days_back`` days.

        A filing that already has a saved trade is not downloaded again. A filing
        with no stock trade has no record, so it is read again until it is older
        than ``days_back``. A filing that fails is saved in no part, and is read
        again on the next run.
        """
        started_at = datetime.now()
        errors: list[str] = []
        records = scanned = tried = failed = 0
        seen = self._existing_trade_keys()

        async with httpx.AsyncClient(
            headers={"User-Agent": self.USER_AGENT}, timeout=30.0
        ) as client:
            try:
                filings = await self._recent_filings(client, days_back)
            except Exception as e:  # noqa: BLE001 - report a broken source as a failure
                logger.error(f"{self.name}: House index failed: {e}")
                return self._result(started_at, 0, [f"House index failed: {e}"], success=False)

            saved_urls = set(self.session.scalars(
                select(CongressionalTrade.source_url)
                .where(CongressionalTrade.chamber == "House").distinct()
            ))
            for filing in filings:
                if not filing.is_electronic:
                    scanned += 1
                    continue
                if filing.url in saved_urls:
                    continue
                tried += 1
                try:
                    trades = await self._read_filing(client, filing)
                except Exception as e:  # noqa: BLE001 - one bad PTR must not abort the run
                    failed += 1
                    errors.append(f"{filing.url}: {e}")
                    logger.warning(f"{self.name}: {errors[-1]}")
                    continue
                for trade in trades:
                    key = self._trade_key(trade)
                    if key not in seen:
                        seen.add(key)
                        self.session.add(trade)
                        records += 1

        try:
            self.session.commit()
        except Exception as e:  # noqa: BLE001
            self.session.rollback()
            errors.append(f"Failed to commit House trades: {e}")
            logger.error(f"{self.name}: {errors[-1]}")
            return self._result(started_at, 0, errors, success=False)

        logger.info(
            f"{self.name}: {len(filings)} PTRs in {days_back} days, {scanned} scanned "
            f"(skipped), {tried} read, {failed} failed, {records} new trades"
        )
        # One odd filing is an error to report. Most filings failing is a format change.
        return self._result(started_at, records, errors, success=failed * 2 <= tried)

    async def collect(self, tickers: list[str]) -> CollectorResult:
        """Do ``collect_all``. A filing is saved in full, so ``tickers`` has no effect."""
        return await self.collect_all()

    async def _recent_filings(
        self, client: httpx.AsyncClient, days_back: int
    ) -> list[HouseFiling]:
        """PTRs filed on or after the cutoff, from each yearly index that applies."""
        today = date.today()
        cutoff = today - timedelta(days=days_back)
        recent: list[HouseFiling] = []
        for year in range(cutoff.year, today.year + 1):
            response = await self._get(client, f"{_BASE_URL}/financial-pdfs/{year}FD.zip")
            new_year = year == today.year and today.month == 1
            if response.status_code == 404 and new_year:
                continue  # the first index of the year is not published yet
            response.raise_for_status()
            filings = parse_index(response.content, year)
            if not filings and not new_year:
                raise ValueError(f"the {year} index contains no PTR")
            recent.extend(f for f in filings if f.filed >= cutoff)
        return recent

    async def _read_filing(
        self, client: httpx.AsyncClient, filing: HouseFiling
    ) -> list[CongressionalTrade]:
        """Download and parse one electronic PTR."""
        response = await self._get(client, filing.url)
        response.raise_for_status()
        trades = []
        for raw in parse_ptr_text(extract_text(response.content)):
            trade = self.parse_trade({
                **raw,
                "representative": filing.representative,
                "disclosure_date": filing.filed.isoformat(),
                "source_url": filing.url,
            }, "House")
            if trade is None:
                raise ValueError(f"invalid trade: {raw}")
            if trade.trade_date > filing.filed:
                # A typing error by the filer. It would look like a new trade on that date.
                logger.warning(f"{self.name}: trade date after filing date, skipped: {raw}")
                continue
            trades.append(trade)
        return trades

    async def _get(self, client: httpx.AsyncClient, url: str) -> httpx.Response:
        """Rate-limited GET with retries. Return a 404 to the caller without a retry."""
        async def fetch() -> httpx.Response:
            response = await client.get(url)
            if response.status_code != 404:
                response.raise_for_status()
            return response

        return await self._retry_with_backoff(fetch)

    def _result(
        self, started_at: datetime, records: int, errors: list[str], *, success: bool
    ) -> CollectorResult:
        return CollectorResult(
            collector_name=self.name, success=success, records_collected=records,
            errors=errors, started_at=started_at, finished_at=datetime.now(),
        )
