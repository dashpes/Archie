"""Collector for institutional holdings from the SEC Form 13F data sets.

The SEC posts one ZIP file each quarter, two to four weeks after the 13F deadline. The file has
all filings of a three-month window, so a stored quarter is always complete. The EDGAR daily index
is faster, but it needs about 9,000 downloads for each quarter and shows partial quarters.

13F identifies a security by CUSIP. The SEC fails-to-deliver files supply the CUSIP to ticker map.

The data is "as filed", so ``clean_holdings`` removes the errors that change a total:
amendments, copies of the book of a related manager, values in thousands, and swapped columns.

The change from the previous quarter uses only the managers that reported in both quarters. Some
managers do not: Norges Bank holds about 1.5% of each large US company, but it files an empty
report for the first and third quarters. A plain difference of the totals shows that as a sale.
"""

from __future__ import annotations

import calendar
import io
import re
import tempfile
import zipfile
from array import array
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import insert, select

from ..storage.institutional_models import InstitutionalHolding, InstitutionalQuarter
from ..storage.research_models import StockCandidate
from .base import BaseCollector, CollectorError, CollectorResult

SEC = "https://www.sec.gov"
DATASETS_PAGE = f"{SEC}/data-research/sec-markets-data/form-13f-data-sets"
FAILS_PAGE = f"{SEC}/data-research/sec-markets-data/fails-deliver-data"

_DATASET_LINK = re.compile(r'href="([^"]*/\d{2}[a-z]{3}\d{4}-(\d{2}[a-z]{3}\d{4})_form13f\.zip)"')
_FAILS_LINK = re.compile(r'href="([^"]*/cnsfails(\d{6})[ab](?:_\d+)?\.zip)"')

_FILING_DEADLINE_DAYS = 45
# Two managers with the same share count in this many names filed the same book.
_MIN_NAMES_FOR_COPY = 10
# Some managers continue to report a CUSIP for months after it is retired.
_CUSIP_HISTORY = timedelta(days=183)
# A share count that moves more than this in one quarter shows a split, a merger, or a new listing.
# Institutions do not trade that much of a large company in one quarter.
_MIN_COMPARABLE_RATIO = 0.7
_MAX_COMPARABLE_RATIO = 1.4


def parse_dataset_links(html: str) -> dict[date, str]:
    """Map each quarter end to the URL of the data set that has its on-time filings.

    The window ends two months after the quarter: a window to 30 November has the quarter that
    ended on 30 September. Files from before 2024 use a different window and do not match.
    """
    links = {}
    for path, window_end in _DATASET_LINK.findall(html):
        end = datetime.strptime(window_end, "%d%b%Y").date()
        year, month = (end.year, end.month - 2) if end.month > 2 else (end.year - 1, 12)
        links[date(year, month, calendar.monthrange(year, month)[1])] = httpx.URL(SEC).join(path)
    return {quarter: str(url) for quarter, url in links.items()}


def read_cusip_map(paths: list[Path], tickers: set[str]) -> dict[str, str]:
    """Map CUSIP to ticker from fails-to-deliver files, for the given tickers only.

    A ticker can have more than one CUSIP, because a reorganization changes the CUSIP. The files
    write BRK-B as BRKB. Symbols outside ``tickers`` are ignored before the newest one is
    selected, because a retired CUSIP ends its life with a placeholder such as XOMZZZZ.
    """
    symbols = {t.replace("-", ""): t for t in tickers}
    newest: dict[str, tuple[str, str]] = {}
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            text = archive.read(archive.namelist()[0]).decode("latin-1")
        if not text.startswith("SETTLEMENT DATE|CUSIP|SYMBOL|"):
            raise CollectorError(f"{path.name}: the fails-to-deliver format changed")
        for line in text.splitlines()[1:]:
            fields = line.split("|")
            if len(fields) < 3 or fields[2] not in symbols:
                continue
            settled, cusip, symbol = fields[:3]
            if settled >= newest.get(cusip, ("", ""))[0]:
                newest[cusip] = (settled, symbols[symbol])
    return {cusip: ticker for cusip, (_, ticker) in newest.items()}


def read_filings(archive: zipfile.ZipFile, period_end: date) -> pd.DataFrame:
    """Holdings reports for one quarter, oldest first, without the ones a later report replaces."""
    submissions = _read_table(
        archive, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK",
                                "PERIODOFREPORT"])
    covers = _read_table(archive, "COVERPAGE", ["ACCESSION_NUMBER", "AMENDMENTTYPE"])
    filings = submissions.merge(covers, on="ACCESSION_NUMBER")
    filings["filed"] = pd.to_datetime(filings["FILING_DATE"], format="%d-%b-%Y")
    filings = filings[
        filings["SUBMISSIONTYPE"].isin(["13F-HR", "13F-HR/A"])
        & (pd.to_datetime(filings["PERIODOFREPORT"], format="%d-%b-%Y")
           == pd.Timestamp(period_end))
    ].sort_values(["filed", "ACCESSION_NUMBER"])
    filings["order"] = range(len(filings))
    # A restatement replaces all earlier reports of the manager. NEW HOLDINGS adds to them.
    is_full = (filings["SUBMISSIONTYPE"] == "13F-HR") | (filings["AMENDMENTTYPE"] != "NEW HOLDINGS")
    last_full = filings[is_full].groupby("CIK")["order"].max()
    return filings[filings["order"] >= filings["CIK"].map(last_full).fillna(-1)]


def read_holdings(
    archive: zipfile.ZipFile, filings: pd.DataFrame, cusips: dict[str, str]
) -> pd.DataFrame:
    """Rows of the information table for the mapped CUSIPs. Bond amounts are left out.

    The table has about 4 million rows, and pandas needs 0.5 GB to read them. A plain loop with
    number arrays needs much less.
    """
    order = dict(zip(filings["ACCESSION_NUMBER"], filings["order"]))
    cusip_names = sorted(cusips)
    cusip_codes = {cusip: code for code, cusip in enumerate(cusip_names)}
    kind_codes = {"": 0, "CALL": 1, "PUT": 2}
    orders, codes, kinds = array("q"), array("q"), array("q")
    values, shares = array("d"), array("d")
    with archive.open(_member(archive, "INFOTABLE")) as raw:
        table = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
        header = table.readline().rstrip("\r\n").split("\t")
        try:
            accession_at, cusip_at, value_at, shares_at, type_at, kind_at = (
                header.index(name) for name in (
                    "ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"))
        except ValueError as e:
            raise CollectorError(f"the 13F INFOTABLE format changed: {e}") from e
        for line in table:
            fields = line.rstrip("\r\n").split("\t")
            code = cusip_codes.get(fields[cusip_at].upper())
            filing = order.get(fields[accession_at])
            if code is None or filing is None or fields[type_at] != "SH":
                continue
            orders.append(filing)
            codes.append(code)
            kinds.append(kind_codes[fields[kind_at].upper()])
            values.append(float(fields[value_at]))
            shares.append(float(fields[shares_at]))
    return pd.DataFrame({
        "order": np.array(orders),
        "cusip": pd.Categorical.from_codes(np.array(codes), cusip_names),
        "kind": pd.Categorical.from_codes(np.array(kinds), ["SHARES", "CALL", "PUT"]),
        "value": np.array(values),
        "shares": np.array(shares),
    })


def clean_holdings(
    filings: pd.DataFrame, holdings: pd.DataFrame, cusips: dict[str, str]
) -> pd.DataFrame:
    """Holdings of each manager by ticker, without double counts and unit errors."""
    rows = holdings.merge(filings[["order", "CIK"]].astype("int64"), on="order")
    # Most NEW HOLDINGS amendments repeat rows of the original. Use only the newest report.
    newest = rows.groupby(["CIK", "cusip", "kind"], observed=True)["order"].transform("max")
    rows = _fix_units(rows[rows["order"] == newest])
    rows = rows[~rows["CIK"].isin(_copied_books(rows))]
    return rows.assign(ticker=rows["cusip"].astype(str).map(cusips))


def aggregate_holdings(rows: pd.DataFrame) -> pd.DataFrame:
    """Totals for each ticker, from the result of ``clean_holdings``."""
    shares = rows[rows["kind"] == "SHARES"]
    totals = shares.groupby("ticker").agg(
        holders=("CIK", "nunique"), shares=("shares", "sum"), value_usd=("value", "sum"))
    for kind in ("CALL", "PUT"):
        options = rows[rows["kind"] == kind].groupby("ticker")["value"].sum()
        totals[f"{kind.lower()}_value_usd"] = options.reindex(totals.index, fill_value=0)
    return totals.round().astype("int64")


def quarter_changes(rows: pd.DataFrame, previous: pd.DataFrame) -> dict[str, dict]:
    """Change in holders and shares, for the managers that reported in both quarters.

    A ticker is absent if no such manager held it before, or if its share counts are not
    comparable because of a split or a merger.
    """
    now = rows[(rows["kind"] == "SHARES") & rows["CIK"].isin(previous["CIK"])]
    before = previous[(previous["kind"] == "SHARES") & previous["CIK"].isin(rows["CIK"])]
    now = now.groupby("ticker").agg(holders=("CIK", "nunique"), shares=("shares", "sum"))
    before = before.groupby("ticker").agg(holders=("CIK", "nunique"), shares=("shares", "sum"))
    both = now.join(before, how="inner", rsuffix="_before")
    changes = {}
    for ticker, row in both.iterrows():
        ratio = row["shares"] / row["shares_before"] if row["shares_before"] else 0
        if _MIN_COMPARABLE_RATIO <= ratio <= _MAX_COMPARABLE_RATIO:
            changes[ticker] = {
                "holders_change": int(row["holders"] - row["holders_before"]),
                "shares_change_pct": round((ratio - 1) * 100, 2),
            }
    return changes


def check_complete(period_end: date, filings: pd.DataFrame, holdings: pd.DataFrame) -> None:
    """Reject a partial quarter, because it looks like a mass exit by institutions."""
    deadline = period_end + timedelta(days=_FILING_DEADLINE_DAYS)
    if filings.empty or filings["filed"].max().date() < deadline:
        raise CollectorError(f"13F quarter {period_end} is partial: no filings at the deadline")
    # About 90% of managers hold at least one large company. Fewer shows a cut-off table.
    with_rows = filings["order"].isin(holdings["order"])
    if filings[with_rows]["CIK"].nunique() < 0.8 * filings["CIK"].nunique():
        raise CollectorError(f"13F quarter {period_end} is partial: holdings rows are missing")


def _fix_units(rows: pd.DataFrame) -> pd.DataFrame:
    """Correct rows with a value in thousands, or with the value and share columns swapped.

    The median of value / shares across all managers is the true price at the quarter end.
    """
    rows = rows.copy()
    shares = rows[(rows["kind"] == "SHARES") & (rows["shares"] > 0)]
    price = (shares["value"] / shares["shares"]).groupby(shares["cusip"], observed=True).median()
    price = rows["cusip"].map(price).astype(float)
    ratio = rows["value"] / rows["shares"] / price
    swapped_ratio = rows["shares"] / rows["value"] / price

    thousands = ratio.between(0.0005, 0.002)
    swapped = ~ratio.between(0.5, 2) & ~thousands & swapped_ratio.between(0.5, 2)
    rows.loc[thousands, "value"] *= 1000
    rows.loc[swapped, ["value", "shares"]] = rows.loc[swapped, ["shares", "value"]].to_numpy()
    return rows


def _copied_books(rows: pd.DataFrame) -> set[int]:
    """Managers whose share positions are identical to those of an earlier manager."""
    shares = rows[rows["kind"] == "SHARES"]
    positions = shares.groupby(["CIK", "cusip"], observed=True)["shares"].sum().reset_index()
    positions["code"] = positions["cusip"].cat.codes
    seen: set[tuple] = set()
    copies: set[int] = set()
    for cik, book in positions.groupby("CIK"):
        if len(book) < _MIN_NAMES_FOR_COPY:
            continue
        key = (book["code"].to_numpy().tobytes(), book["shares"].to_numpy().tobytes())
        if key in seen:
            copies.add(cik)
        seen.add(key)
    return copies


def _member(archive: zipfile.ZipFile, table: str) -> str:
    for name in archive.namelist():
        if name.rsplit("/", 1)[-1] == f"{table}.tsv":
            return name
    raise CollectorError(f"the 13F data set has no {table}.tsv")


def _read_table(archive: zipfile.ZipFile, table: str, columns: list[str]) -> pd.DataFrame:
    with archive.open(_member(archive, table)) as f:
        return pd.read_csv(
            f, sep="\t", dtype=str, keep_default_na=False, quoting=3, usecols=columns)


class InstitutionalCollector(BaseCollector):
    """Quarterly 13F totals for the members of the stock universe."""

    name = "institutional"
    rate_limit_calls = 2
    rate_limit_period = 1

    @property
    def USER_AGENT(self) -> str:
        contact = (self.config.sec_contact_email or "").strip() or "contact@financewatchdog.app"
        return f"FinanceWatchdog/1.0 ({contact})"

    async def collect_all(self, *, quarters: int = 2) -> CollectorResult:
        """Store each of the newest ``quarters`` data sets that is not stored yet.

        A run without a new data set makes one request and succeeds with zero records.
        """
        started_at = datetime.now()
        records = 0
        errors: list[str] = []
        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": self.USER_AGENT}, timeout=120.0
            ) as client:
                page = await self._retry_with_backoff(self._get_text, client, DATASETS_PAGE)
                links = parse_dataset_links(page)
                # Each stored quarter also needs the one before it, for the change.
                periods = sorted(links)[-(quarters + 1):]
                if len(periods) <= quarters:
                    raise CollectorError(f"the SEC page has only {len(links)} 13F data set links")
                stored = set(self.session.scalars(select(InstitutionalQuarter.period_end)))
                while len(periods) > 1 and periods[1] in stored:
                    periods.pop(0)
                if len(periods) > 1:
                    with tempfile.TemporaryDirectory() as tmp:
                        records = await self._store_quarters(client, links, periods, Path(tmp))
        except Exception as e:  # noqa: BLE001 - the result carries the failure to the job log
            self.session.rollback()
            errors.append(str(e))
            logger.error(f"{self.name}: {e}")

        return CollectorResult(
            collector_name=self.name,
            success=not errors,
            records_collected=records,
            errors=errors,
            started_at=started_at,
            finished_at=datetime.now(),
        )

    async def collect(self, tickers: list[str]) -> CollectorResult:
        """The data set has all tickers in one file, so ``tickers`` has no effect."""
        return await self.collect_all()

    async def collect_single(self, ticker: str) -> int:
        """There is no collection for one ticker."""
        logger.debug(f"{self.name}: collect_single({ticker}) is a no-op")
        return 0

    async def _load_cusip_map(
        self, client: httpx.AsyncClient, since: date, folder: Path
    ) -> dict[str, str]:
        """CUSIP map from the fails-to-deliver files, from before the quarter end until now."""
        tickers = set(self.session.scalars(
            select(StockCandidate.ticker).where(StockCandidate.in_universe.is_(True))))
        if not tickers:
            raise CollectorError("the stock universe is empty; run the universe collector first")
        page = await self._retry_with_backoff(self._get_text, client, FAILS_PAGE)
        urls = [str(httpx.URL(SEC).join(path)) for path, month in _FAILS_LINK.findall(page)
                if month >= f"{since:%Y%m}"]
        if not urls:
            raise CollectorError("the SEC page has no fails-to-deliver links")
        paths = []
        for url in urls:
            path = folder / url.rsplit("/", 1)[-1]
            await self._retry_with_backoff(self._download, client, url, path)
            paths.append(path)

        cusips = read_cusip_map(paths, tickers)
        unmapped = sorted(tickers - set(cusips.values()))
        if unmapped:
            logger.warning(f"{self.name}: no CUSIP for {len(unmapped)} tickers: {unmapped}")
        if len(unmapped) > 0.1 * len(tickers):
            raise CollectorError(f"{len(unmapped)} of {len(tickers)} tickers have no CUSIP")
        return cusips

    async def _store_quarters(
        self, client: httpx.AsyncClient, links: dict[date, str], periods: list[date],
        folder: Path,
    ) -> int:
        """Store all periods after the first one. The first one is only the base for the change."""
        cusips = await self._load_cusip_map(client, periods[0] - _CUSIP_HISTORY, folder)
        _, previous_managers, previous = await self._load_quarter(
            client, periods[0], links[periods[0]], cusips, folder)
        records = 0
        for before, period_end in zip(periods, periods[1:]):
            if (period_end - before).days > 92:
                raise CollectorError(f"the SEC page has no 13F data set for the quarter "
                                     f"between {before} and {period_end}")
            url = links[period_end]
            published, managers, rows = await self._load_quarter(
                client, period_end, url, cusips, folder)
            if managers < 0.9 * previous_managers:
                raise CollectorError(f"13F quarter {period_end} is partial: {managers} managers, "
                                     f"{previous_managers} in the quarter before")
            totals = aggregate_holdings(rows)
            absent = sorted(set(cusips.values()) - set(totals.index))
            if absent:
                logger.warning(f"{self.name}: no 13F holdings at {period_end} for {absent}")
            changes = quarter_changes(rows, previous)
            no_change = {"holders_change": None, "shares_change_pct": None}
            # Quarters go in together with their holdings, so a stored quarter is complete.
            self.session.add(InstitutionalQuarter(
                period_end=period_end, published_date=published, managers=managers,
                source_url=url))
            self.session.execute(insert(InstitutionalHolding), [
                {"period_end": period_end, **row, **changes.get(row["ticker"], no_change)}
                for row in totals.reset_index().to_dict("records")
            ])
            self.session.commit()
            logger.info(f"{self.name}: {period_end}: {len(totals)} tickers, {managers} managers")
            records += len(totals)
            previous_managers, previous = managers, rows
        return records

    async def _load_quarter(
        self, client: httpx.AsyncClient, period_end: date, url: str, cusips: dict[str, str],
        folder: Path,
    ) -> tuple[date, int, pd.DataFrame]:
        """Download, check, and clean one quarter. Returns the post date, managers, and rows."""
        path = folder / "form13f.zip"
        published = await self._retry_with_backoff(self._download, client, url, path)
        with zipfile.ZipFile(path) as archive:
            filings = read_filings(archive, period_end)
            holdings = read_holdings(archive, filings, cusips)
        check_complete(period_end, filings, holdings)
        return published, filings["CIK"].nunique(), clean_holdings(filings, holdings, cusips)

    async def _get_text(self, client: httpx.AsyncClient, url: str) -> str:
        response = await client.get(url)
        response.raise_for_status()
        return response.text

    async def _download(self, client: httpx.AsyncClient, url: str, path: Path) -> date:
        """Save a file to disk. Returns the day the SEC posted it."""
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with path.open("wb") as f:
                async for block in response.aiter_bytes():
                    f.write(block)
            return parsedate_to_datetime(response.headers["Last-Modified"]).date()
