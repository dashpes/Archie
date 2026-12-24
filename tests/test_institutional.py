"""Tests for the SEC Form 13F collector. The fixtures use the real file layouts."""

from __future__ import annotations

import zipfile
from datetime import date

import httpx
import pytest

from investment_monitor.collectors.institutional import (
    DATASETS_PAGE,
    InstitutionalCollector,
    aggregate_holdings,
    clean_holdings,
    parse_dataset_links,
    quarter_changes,
    read_cusip_map,
    read_filings,
    read_holdings,
)
from investment_monitor.config import Settings
from investment_monitor.storage import StockCandidate, get_session, init_db
from investment_monitor.storage.institutional_models import (
    InstitutionalHolding,
    InstitutionalQuarter,
)
from investment_monitor.storage.institutional_operations import (
    get_latest_institutional_holdings,
    latest_institutional_quarter,
)

Q1, Q2, Q3 = date(2026, 3, 31), date(2026, 6, 30), date(2026, 9, 30)
AAPL, BRKB = "037833100", "084670702"
CUSIPS = {AAPL: "AAPL", BRKB: "BRK-B"}
FOLDER = "/files/datastandardsinnovation/data/form-13f-data-sets"
PAGE = "\n".join(
    f'<a href="{FOLDER}/{name}_form13f.zip">13F</a>'
    for name in ("01sep2026-30nov2026", "01jun2026-31aug2026", "01mar2026-31may2026", "2023q4")
)
FAILS_PAGE_HTML = '<a href="/files/data/fails-deliver-data/cnsfails202609a_0.zip">September</a>'


def filing(accession, cik, period=Q3, *, form="13F-HR", filed=None, amendment=""):
    filed = filed or {Q1: "15-MAY-2026", Q2: "14-AUG-2026", Q3: "16-NOV-2026"}[period]
    return (accession, filed, form, cik, period.strftime("%d-%b-%Y").upper(), amendment)


def holding(accession, cusip, value, shares, *, kind="", unit="SH"):
    return (accession, cusip, value, shares, unit, kind)


def write_dataset(path, filings, holdings):
    submission = ["ACCESSION_NUMBER\tFILING_DATE\tSUBMISSIONTYPE\tCIK\tPERIODOFREPORT"]
    cover = ["ACCESSION_NUMBER\tREPORTCALENDARORQUARTER\tISAMENDMENT\tAMENDMENTNO\tAMENDMENTTYPE"]
    for accession, filed, form, cik, period, amendment in filings:
        submission.append(f"{accession}\t{filed}\t{form}\t{cik}\t{period}")
        cover.append(f"{accession}\t{period}\t{'Y' if amendment else 'N'}\t\t{amendment}")
    info = ["ACCESSION_NUMBER\tINFOTABLE_SK\tNAMEOFISSUER\tTITLEOFCLASS\tCUSIP\tFIGI\tVALUE\t"
            "SSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\tINVESTMENTDISCRETION\tOTHERMANAGER\t"
            "VOTING_AUTH_SOLE\tVOTING_AUTH_SHARED\tVOTING_AUTH_NONE"]
    for i, (accession, cusip, value, shares, unit, kind) in enumerate(holdings):
        info.append(f'{accession}\t{i}\tSOME "ISSUER\tCOM\t{cusip}\t\t{value}\t{shares}\t{unit}\t'
                    f"{kind}\tSOLE\t\t{shares}\t0\t0")
    with zipfile.ZipFile(path, "w") as archive:
        for name, lines in (("SUBMISSION", submission), ("COVERPAGE", cover), ("INFOTABLE", info)):
            archive.writestr(f"{name}.tsv", "\n".join(lines) + "\n")


def write_fails(path, *rows):
    lines = ["SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE", *rows,
             f"Trailer record count {len(rows)}", "Trailer total quantity of shares 1"]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("cnsfails.txt", "\r\n".join(lines).encode("latin-1"))


def clean(tmp_path, filings, holdings, cusips=CUSIPS, period=Q3):
    path = tmp_path / "set.zip"
    write_dataset(path, filings, holdings)
    with zipfile.ZipFile(path) as archive:
        kept = read_filings(archive, period)
        return clean_holdings(kept, read_holdings(archive, kept, cusips), cusips)


def test_dataset_links_map_each_window_to_its_quarter():
    links = parse_dataset_links(PAGE + f'<a href="{FOLDER}/01dec2025-28feb2026_form13f.zip">')
    assert sorted(links) == [date(2025, 12, 31), Q1, Q2, Q3]
    assert links[Q3] == f"https://www.sec.gov{FOLDER}/01sep2026-30nov2026_form13f.zip"


def test_cusip_map_handles_share_classes_and_retired_cusips(tmp_path):
    path = tmp_path / "cnsfails202607a.zip"
    write_fails(
        path,
        "20260701|084670702|BRKB|10|BERKSHIRE HATHWY INC(HLDG CO)B|592.94",
        "20260701|30231G102|XOM|10|EXXON MOBIL CORPORATION|149.38",
        "20260702|30231G102|XOMZZZZ|10|EXXON MOBIL CORPORATION|149.38",
        "20260706|30233Q108|XOM|10|EXXONMOBIL HLDGS CORPORATION|137.09",
        "20260706|B9151N105|TTAM|10|TITAN AMER SA COM|11.25",
    )
    assert read_cusip_map([path], {"BRK-B", "XOM"}) == {
        "084670702": "BRK-B", "30231G102": "XOM", "30233Q108": "XOM"}


def test_totals_keep_options_apart_and_ignore_bonds_and_other_quarters(tmp_path):
    rows = clean(
        tmp_path,
        [filing("a", "1"), filing("b", "2"), filing("old", "3", Q2), filing("n", "4", form="13F-NT")],
        [
            holding("a", AAPL, 20_000, 100), holding("a", AAPL, 10_000, 50),  # two lots, one holder
            holding("b", AAPL, 40_000, 200),
            holding("b", AAPL, 2_000, 10, kind="Call"), holding("b", AAPL, 6_000, 30, kind="Put"),
            holding("b", AAPL, 9_999, 9_999, unit="PRN"),
            holding("old", AAPL, 200_000, 1_000),
        ],
    )
    assert aggregate_holdings(rows).loc["AAPL"].to_dict() == {
        "holders": 2, "shares": 350, "value_usd": 70_000,
        "call_value_usd": 2_000, "put_value_usd": 6_000,
    }


def test_amendments_do_not_double_count(tmp_path):
    rows = clean(
        tmp_path,
        [
            filing("r1", "1", filed="02-NOV-2026"),
            filing("r2", "1", form="13F-HR/A", filed="20-NOV-2026", amendment="RESTATEMENT"),
            filing("n1", "2", filed="02-NOV-2026"),
            filing("n2", "2", form="13F-HR/A", filed="20-NOV-2026", amendment="NEW HOLDINGS"),
        ],
        [
            holding("r1", AAPL, 20_000, 100), holding("r1", BRKB, 50_000, 100),
            holding("r2", AAPL, 18_000, 90),  # the restatement also removes BRK-B
            holding("n1", AAPL, 2_000, 10),
            holding("n2", AAPL, 2_000, 10), holding("n2", BRKB, 2_500, 5),  # repeats AAPL
        ],
    )
    assert aggregate_holdings(rows)["shares"].to_dict() == {"AAPL": 100, "BRK-B": 5}


def test_unit_errors_are_corrected(tmp_path):
    accurate = [holding(a, AAPL, 20_000, 100) for a in ("a", "b", "c")]
    rows = clean(
        tmp_path,
        [filing(a, str(i)) for i, a in enumerate(("a", "b", "c", "thousands", "swapped"))],
        [*accurate, holding("thousands", AAPL, 20_000, 100_000),
         holding("swapped", AAPL, 1_000, 200_000)],
    )
    total = aggregate_holdings(rows).loc["AAPL"]
    assert total["shares"] == 300 + 100_000 + 1_000
    assert total["value_usd"] == 60_000 + 20_000_000 + 200_000


@pytest.mark.parametrize(("names", "holders"), [(10, 1), (9, 2)])
def test_a_copied_book_counts_once(tmp_path, names, holders):
    cusips = {f"{i:09d}": f"T{i}" for i in range(names)}
    book = [(cusip, 1_000 + i) for i, cusip in enumerate(cusips)]
    rows = clean(
        tmp_path, [filing("a", "1"), filing("b", "2")],
        [holding(a, cusip, shares * 10, shares) for a in ("a", "b") for cusip, shares in book],
        cusips,
    )
    assert set(aggregate_holdings(rows)["holders"]) == {holders}


def test_change_uses_only_managers_in_both_quarters(tmp_path):
    before = clean(
        tmp_path, [filing("a", "1", Q2), filing("absent", "2", Q2), filing("c", "3", Q2)],
        [holding("a", AAPL, 20_000, 100), holding("absent", AAPL, 100_000, 500),
         holding("c", BRKB, 50_000, 100)],
        period=Q2,
    )
    now = clean(
        tmp_path, [filing("a", "1"), filing("absent", "2"), filing("c", "3"), filing("d", "4")],
        [holding("a", AAPL, 22_000, 110), holding("c", AAPL, 2_000, 10),
         holding("d", AAPL, 20_000, 100), holding("c", BRKB, 50_000, 200)],
    )
    # BRK-B doubled, which is a split and not a purchase.
    assert quarter_changes(now, before) == {
        "AAPL": {"holders_change": 1, "shares_change_pct": 20.0}}


# ---- the whole run, without the network ---------------------------------------------------


@pytest.fixture
def source(tmp_path):
    """Three data sets. Three managers hold 100 AAPL shares; the first one buys 10 each quarter."""
    folder = tmp_path / "source"
    folder.mkdir()
    windows = ("01mar2026-31may2026", "01jun2026-31aug2026", "01sep2026-30nov2026")
    for step, (period, window) in enumerate(zip((Q1, Q2, Q3), windows)):
        write_dataset(
            folder / f"{window}_form13f.zip",
            [filing(str(cik), str(cik), period) for cik in (1, 2, 3)],
            [holding(str(cik), AAPL, 20_000, 100 + (10 * step if cik == 1 else 0))
             for cik in (1, 2, 3)],
        )
    write_fails(folder / "cnsfails202609a_0.zip", "20260901|037833100|AAPL|1|APPLE INC|250.00")
    return folder


@pytest.fixture
def make_collector(tmp_path, source, monkeypatch):
    init_db(tmp_path / "t.db")
    with get_session() as s:
        s.add(StockCandidate(ticker="AAPL", in_universe=True))

    def make(session, page=PAGE):
        collector = InstitutionalCollector(session, Settings(_env_file=None))
        collector.rate_limit_calls = 1_000
        collector.retry_delay = 0

        async def get_text(client, url):
            return page if url == DATASETS_PAGE else FAILS_PAGE_HTML

        async def download(client, url, path):
            path.write_bytes((source / url.rsplit("/", 1)[-1]).read_bytes())
            return date(2026, 12, 14)

        monkeypatch.setattr(collector, "_get_text", get_text)
        monkeypatch.setattr(collector, "_download", download)
        return collector

    return make


async def test_collect_all_stores_two_quarters_and_is_idempotent(make_collector):
    with get_session() as s:
        result = await make_collector(s).collect_all()
        assert (result.success, result.records_collected) == (True, 2)
    with get_session() as s:
        again = await make_collector(s).collect_all()
        assert (again.success, again.records_collected) == (True, 0)
        quarter = latest_institutional_quarter(s)
        assert (quarter.period_end, quarter.managers) == (Q3, 3)
        assert quarter.published_date == date(2026, 12, 14)
        row = get_latest_institutional_holdings(s)["AAPL"]
        assert (row.period_end, row.shares, row.holders, row.holders_change) == (Q3, 320, 3, 0)
        assert row.shares_change_pct == pytest.approx(3.23)
        assert s.query(InstitutionalHolding).count() == 2


async def test_a_partial_quarter_fails_and_is_not_stored(make_collector, source):
    write_dataset(
        source / "01sep2026-30nov2026_form13f.zip",
        [filing("1", "1", filed="20-OCT-2026")], [holding("1", AAPL, 20_000, 100)],
    )
    with get_session() as s:
        result = await make_collector(s).collect_all()
        assert not result.success and "partial" in result.errors[0]
        assert [q.period_end for q in s.query(InstitutionalQuarter)] == [Q2]


async def test_a_quarter_without_most_managers_fails(make_collector, source):
    write_dataset(
        source / "01sep2026-30nov2026_form13f.zip",
        [filing("1", "1")], [holding("1", AAPL, 20_000, 100)],
    )
    with get_session() as s:
        result = await make_collector(s).collect_all()
        assert not result.success and "1 managers, 3 in the quarter before" in result.errors[0]


async def test_a_cut_off_holdings_table_fails(make_collector, source):
    write_dataset(
        source / "01sep2026-30nov2026_form13f.zip",
        [filing(str(cik), str(cik)) for cik in (1, 2, 3)], [holding("1", AAPL, 20_000, 100)],
    )
    with get_session() as s:
        result = await make_collector(s).collect_all()
        assert not result.success and "holdings rows are missing" in result.errors[0]


async def test_a_page_without_links_is_a_failure(make_collector):
    with get_session() as s:
        result = await make_collector(s, page="<html>moved</html>").collect_all()
        assert not result.success and "data set links" in result.errors[0]


async def test_download_returns_the_day_the_sec_posted_the_file(tmp_path):
    def respond(request):
        return httpx.Response(
            200, content=b"zip", headers={"Last-Modified": "Mon, 14 Dec 2026 18:37:12 GMT"})

    collector = InstitutionalCollector(None, Settings(_env_file=None))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        posted = await collector._download(client, "https://www.sec.gov/x.zip", tmp_path / "x.zip")
    assert posted == date(2026, 12, 14)
    assert (tmp_path / "x.zip").read_bytes() == b"zip"
