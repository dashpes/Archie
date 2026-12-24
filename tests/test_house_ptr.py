"""Tests for the House PTR collector. The text samples copy the format of real filings."""

from __future__ import annotations

import asyncio
import io
import zipfile
from datetime import date, timedelta

import httpx
import pytest
from sqlalchemy import select

from investment_monitor.analysis.confluence import _amount_midpoint, gather_congress_evidence
from investment_monitor.collectors import house_ptr
from investment_monitor.collectors.house_ptr import (
    HouseTradesCollector,
    parse_index,
    parse_ptr_text,
    politician_name,
)
from investment_monitor.config import Settings
from investment_monitor.storage import CongressionalTrade, get_session, init_db

TODAY = date.today()
HEADING = (
    "ID Owner Asset Transaction\nType\nDate Notification\nDate\n"
    "Amount Cap.\nGains >\n$200?\n"
)
# The PDF font has no text for small capitals, so pypdf gives nulls.
NEW = "F\x00\x00\x00\x00\x00 S\x00\x00\x00\x00\x00: New\n"
SUBHOLDING = "S\x00\x00\x00\x00\x00\x00\x00\x00\x00 O\x00: Family Trust\n"


def _ptr(rows: str) -> str:
    return (
        "P\x00\x00\x00 T\x00\x00\x00 R\x00\x00\x00\nName: Hon. Jane Doe\n"
        f"{HEADING}{rows}"
        "* For the complete list of asset type abbreviations, please visit https://x.\n"
        "Digitally Signed: Hon. Jane Doe , 12/18/2026\nFiling ID #20038037"
    )


def _row(ticker="NVDA", code="ST", kind="P", traded="12/11/2026", amount="$1,001 - $15,000"):
    return (
        f"SP Some Company Common\nStock ({ticker}) [{code}]\n"
        f"{kind} {traded} 12/11/2026 {amount}\n{NEW}{SUBHOLDING}"
    )


def test_rows_wrapped_over_lines():
    rows = parse_ptr_text(_ptr(
        "SP Accenture plc Class A Ordinary Shares\n(ACN) [ST]\n"
        f"S (partial) 12/10/2026 12/11/2026 $15,001 -\n$50,000\n{NEW}{SUBHOLDING}"
        f"Evergy, Inc. (EVRG) [ST] P 12/11/2026 12/12/2026 $1,001 - $15,000\n{NEW}"
    ))
    assert rows == [
        {"transaction_date": "12/10/2026", "ticker": "ACN", "type": "Sale (partial)",
         "asset_description": "Accenture plc Class A Ordinary Shares (ACN) [ST]",
         "amount": "$15,001 - $50,000"},
        {"transaction_date": "12/11/2026", "ticker": "EVRG", "type": "Purchase",
         "asset_description": "Evergy, Inc. (EVRG) [ST]", "amount": "$1,001 - $15,000"},
    ]


def test_row_split_by_a_page_break():
    """The end of the asset and of the amount can follow the next page heading."""
    rows = parse_ptr_text(_ptr(
        "JT ExxonMobil Holdings Corporation S (partial) 12/15/2026 12/18/2026 $15,001 -\n"
        f"Filing ID #20038037\n{HEADING}Common Stock (XOM) [ST] $50,000\n{NEW}{SUBHOLDING}"
        f"{_row('AMD')}"
    ))
    assert [(r["ticker"], r["amount"]) for r in rows] == [
        ("XOM", "$15,001 - $50,000"), ("AMD", "$1,001 - $15,000"),
    ]


@pytest.mark.parametrize("code", ["OP", "CS", "GS", "OT", "PS"])
def test_only_stock_rows_are_kept(code):
    """An option shows the ticker of its stock, but it is not a share purchase."""
    rows = parse_ptr_text(_ptr(
        _row("MSFT", code) + "D\x00\x00: Call options; Strike price $340; Expires 2/19/2027\n"
        + _row("AMD")
    ))
    assert [r["ticker"] for r in rows] == ["AMD"]


def test_wrapped_description_does_not_change_the_next_row():
    rows = parse_ptr_text(_ptr(
        _row("HZN", kind="E") + "D\x00\x00: Exchange of NorthWestern (NWE) for Bright Horizon\n"
        "(HZN) following merger.\n" + _row("KMX")
    ))
    assert [(r["ticker"], r["type"]) for r in rows] == [("HZN", "Exchange"), ("KMX", "Purchase")]


def test_deleted_row_is_not_a_trade():
    deleted = _row("AAPL").replace(": New", ": Deleted")
    amended = "2000164032 " + _row("STRC").replace(": New", ": Amended")
    rows = parse_ptr_text(_ptr(deleted + amended))
    assert [r["ticker"] for r in rows] == ["STRC"]
    assert rows[0]["asset_description"].startswith("Some Company")


def test_amount_forms():
    rows = parse_ptr_text(_ptr(
        _row(amount="$710.52") + _row(amount="Spouse/DC Over\n$1,000,000")
    ))
    assert [r["amount"] for r in rows] == ["$711", "Spouse/DC Over $1,000,000"]
    assert [_amount_midpoint(r["amount"]) for r in rows] == [711, 1_000_000]


def test_stock_without_a_ticker_is_skipped():
    assert parse_ptr_text(_ptr(
        f"Private Company Inc [ST] P 12/11/2026 12/11/2026 $1,001 - $15,000\n{NEW}"
    )) == []


@pytest.mark.parametrize("text", [
    "",
    _ptr(""),
    _ptr(_row(kind="X")),
    _ptr(_row(traded="Dec 11")),
    _ptr(_row(amount="$15,001 -")),
    _ptr(_row() + _row().replace(NEW, "")),
    _ptr(_row().replace(NEW, "") + _row()),
])
def test_unknown_format_raises(text):
    with pytest.raises(ValueError):
        parse_ptr_text(text)


def test_politician_name_is_one_form_for_each_member():
    assert politician_name("John J Mr", "McGuire") == politician_name("John", "McGuire")
    assert politician_name("Thomas H.", "Kean") == "Thomas Kean"
    assert politician_name("Lucia Kay Ms", "McBath") == "Lucia Kay McBath"


def _index(entries, year=TODAY.year) -> bytes:
    members = "".join(
        f"<Member><Prefix>Hon.</Prefix><Last>{last}</Last><First>Jane</First><Suffix />"
        f"<FilingType>{kind}</FilingType><StateDst>CA11</StateDst><Year>{year}</Year>"
        f"<FilingDate>{filed.month}/{filed.day}/{filed.year}</FilingDate>"
        f"<DocID>{doc_id}</DocID></Member>"
        for last, kind, filed, doc_id in entries
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{year}FD.xml", "\ufeff" + (
            f'<?xml version="1.0" encoding="utf-8"?><FinancialDisclosure>{members}'
            "</FinancialDisclosure>"
        ))
    return buffer.getvalue()


def test_parse_index_keeps_ptrs_only():
    filings = parse_index(_index([
        ("Doe", "P", TODAY, "20038076"), ("Roe", "C", TODAY, "10078673"),
        ("Poe", "P", TODAY, "9116452"),
    ]), TODAY.year)
    assert [(f.representative, f.filed, f.is_electronic) for f in filings] == [
        ("Jane Doe", TODAY, True), ("Jane Poe", TODAY, False),
    ]
    assert filings[0].url.endswith(f"/ptr-pdfs/{TODAY.year}/20038076.pdf")


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the collector against a fake Clerk site. Return the result and the PDFs read."""
    init_db(tmp_path / "t.db")
    monkeypatch.setattr(house_ptr, "extract_text", lambda content: content.decode())
    monkeypatch.setattr(HouseTradesCollector, "max_retries", 0)
    monkeypatch.setattr(HouseTradesCollector, "rate_limit_calls", 1000)
    real_client = httpx.AsyncClient

    def _run(entries, pdfs, *, index_status=200, today=TODAY):
        read = []
        fake_date = type("FakeDate", (date,), {"today": classmethod(lambda cls: today)})
        monkeypatch.setattr(house_ptr, "date", fake_date)

        def handler(request):
            name = request.url.path.rsplit("/", 1)[-1]
            if name.endswith(".zip"):
                year = int(name[:4])
                own = [e for e in entries if e[2].year == year]
                if year < today.year:  # a complete year always has PTRs
                    own.append(("Old", "P", date(year, 1, 2), "20000009"))
                elif not own and index_status == 200:
                    return httpx.Response(404)
                return httpx.Response(index_status, content=_index(own, year))
            read.append(name.removesuffix(".pdf"))
            text = pdfs.get(read[-1])
            return httpx.Response(200, content=text.encode()) if text else httpx.Response(404)

        monkeypatch.setattr(
            house_ptr.httpx, "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )
        with get_session() as session:
            result = asyncio.run(HouseTradesCollector(session, Settings()).collect_all())
        return result, read

    return _run


def test_collect_saves_house_trades_and_reads_each_filing_once(run):
    traded = (TODAY - timedelta(days=5)).strftime("%m/%d/%Y")
    entries = [
        ("Doe", "P", TODAY, "20000001"),
        ("Roe", "P", TODAY, "20000002"),
        ("Poe", "P", TODAY, "9116452"),  # paper
        ("Old", "P", TODAY - timedelta(days=30), "20000003"),
    ]
    pdfs = {
        # The same trade for the spouse and for the member has one key.
        "20000001": _ptr(_row(traded=traded) * 2 + _row(traded=traded, kind="S")),
        "20000002": _ptr(_row(traded=traded, code="OP")),
    }
    result, read = run(entries, pdfs)
    assert result.success and result.records_collected == 2 and not result.errors
    assert read == ["20000001", "20000002"]
    with get_session() as session:
        trade = session.scalars(
            select(CongressionalTrade).where(CongressionalTrade.trade_type == "buy")
        ).one()
        assert (trade.politician, trade.chamber) == ("Jane Doe", "House")
        assert trade.disclosure_date == TODAY
        assert trade.source_url.endswith("/20000001.pdf")
        evidence = gather_congress_evidence(session, 30, TODAY)
        assert [(e.ticker, e.actor) for e in evidence] == [("NVDA", "Jane Doe")]

    result, read = run(entries, pdfs)
    assert result.success and result.records_collected == 0
    assert read == ["20000002"]  # no stock trade is saved for it


def test_bad_filing_is_reported_and_read_again(run):
    entries = [("Doe", "P", TODAY, "20000001"), ("Roe", "P", TODAY, "20000002")]
    broken = _ptr(_row("AMD") + _row(kind="X"))
    result, _ = run(entries, {"20000001": _ptr(_row()), "20000002": broken})
    assert result.success and result.records_collected == 1
    assert "20000002.pdf" in result.errors[0]

    result, read = run(entries, {"20000002": _ptr(_row("AMD") + _row("KMX"))})
    assert read == ["20000002"] and result.records_collected == 2


def test_trade_dated_after_the_filing_is_skipped(run):
    typo = _row("SONY", traded=(TODAY + timedelta(days=9)).strftime("%m/%d/%Y"))
    result, _ = run([("Doe", "P", TODAY, "20000001")], {"20000001": _ptr(typo + _row("AMD"))})
    assert result.success and result.records_collected == 1


def test_format_change_is_a_failure(run):
    result, _ = run([("Doe", "P", TODAY, "20000001")], {"20000001": "new layout"})
    assert not result.success and result.records_collected == 0


def test_index_failure_is_a_failure(run):
    result, _ = run([], {}, index_status=503)
    assert not result.success and "House index failed" in result.errors[0]


def test_january_reads_the_previous_year_index(run):
    """The index of the new year can be absent for the first days of January."""
    entries = [("Doe", "P", date(2026, 12, 30), "20000001")]
    result, read = run(entries, {"20000001": _ptr(_row())}, today=date(2027, 1, 3))
    assert result.success and result.records_collected == 1 and read == ["20000001"]


def test_missing_index_is_a_failure_after_january(run):
    result, _ = run([], {}, today=date(2027, 3, 1))
    assert not result.success
