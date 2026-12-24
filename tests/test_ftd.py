"""Tests for the SEC fails-to-deliver collector and its storage."""

from __future__ import annotations

import io
import zipfile
from datetime import date

import httpx
import pytest

from investment_monitor.collectors import ftd
from investment_monitor.collectors.ftd import (
    PAGE_URL,
    FailsToDeliverCollector,
    parse_fails,
    parse_file_links,
    public_date_of,
)
from investment_monitor.config import Settings
from investment_monitor.storage import StockCandidate, get_session, init_db
from investment_monitor.storage.ftd_models import FailToDeliver, get_fails_to_deliver

HEADER = "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE"
RECORDS = [
    "20261116|037833100|AAPL|1200|APPLE INC|270.10",
    "20261116|084670702|BRKB|300|BERKSHIRE HATHWY INC(HLDG CO)B|.",
    "20261116|98989X100|ZZTOP|5|NOT IN THE UNIVERSE|1.00",
    "20261117|037833100|AAPL|1500|APPLE INC|",
]
FOLDER = "/files/data/fails-deliver-data"
PUBLIC = date(2026, 12, 15)
UNIVERSE = ["AAPL", "BRK-B"]


def _text(records=RECORDS, count=None):
    trailer = [
        f"Trailer record count {len(records) if count is None else count}",
        "Trailer total quantity of shares 3005",
    ]
    return "\n".join([HEADER, *records, *trailer, ""])


def _zip(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("cnsfails.txt", text.encode("latin-1"))
    return buffer.getvalue()


def _page(*names):
    return "".join(f'<a href="{FOLDER}/{n}">x</a>' for n in names)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Return a function that runs the collector against a fake SEC site."""
    init_db(tmp_path / "t.db")
    with get_session() as s:
        s.add_all(StockCandidate(ticker=t, in_universe=True) for t in UNIVERSE)
    monkeypatch.setattr(FailsToDeliverCollector, "rate_limit_calls", 1000)
    monkeypatch.setattr(FailsToDeliverCollector, "max_retries", 0)
    real_client = httpx.AsyncClient

    async def _run(page, files):
        def handler(request):
            url = str(request.url)
            if url == PAGE_URL:
                return httpx.Response(200, text=page)
            name = url.rsplit("/", 1)[1]
            if name not in files:
                return httpx.Response(404)
            return httpx.Response(
                200,
                content=files[name],
                headers={"Last-Modified": "Tue, 15 Dec 2026 12:47:18 GMT"},
            )

        monkeypatch.setattr(
            ftd.httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )
        with get_session() as s:
            return await FailsToDeliverCollector(s, Settings()).collect_all()

    return _run


def test_links_are_newest_first_and_keep_old_paths():
    html = (
        '<a href="/files/data/fails-deliver-data/cnsfails202611a.zip">'
        '<a href="/files/data/other/fails-deliver-data/cnsfails202308b_0.zip">'
        '<a href="/files/data/fails-deliver-data/cnsfails202611b.zip">'
        '<a href="/files/data/fails-deliver-data/cnsp_sec_fails_2009q1.zip">'
    )
    assert parse_file_links(html) == [
        ("202611b", "https://www.sec.gov/files/data/fails-deliver-data/cnsfails202611b.zip"),
        ("202611a", "https://www.sec.gov/files/data/fails-deliver-data/cnsfails202611a.zip"),
        (
            "202308b",
            "https://www.sec.gov/files/data/other/fails-deliver-data/cnsfails202308b_0.zip",
        ),
    ]


def test_public_date_uses_header_in_eastern_time():
    header = "Wed, 16 Dec 2026 02:00:00 GMT"
    assert public_date_of("202611b", header, date(2026, 12, 23)) == date(2026, 12, 15)


def test_public_date_without_header_is_late_but_not_in_the_future():
    later = date(2027, 6, 1)
    assert public_date_of("202611a", None, later) == date(2026, 12, 7)
    assert public_date_of("202611b", None, later) == date(2026, 12, 22)
    assert public_date_of("202611b", None, date(2026, 12, 16)) == date(2026, 12, 16)


def test_parse_maps_share_class_and_missing_price():
    rows = {(r["ticker"], r["settlement_date"].day): r for r in parse_fails(
        _text(), UNIVERSE, PUBLIC)}
    assert set(rows) == {("AAPL", 16), ("BRK-B", 16), ("AAPL", 17)}
    assert rows["AAPL", 16]["quantity"] == 1200 and rows["AAPL", 16]["price"] == 270.10
    assert rows["BRK-B", 16]["price"] is None  # "."
    assert rows["AAPL", 17]["price"] is None  # blank


def test_parse_keeps_larger_balance_when_a_symbol_has_two_cusips():
    records = [
        "20260831|42227T303|HCWC|11090|HEALTHY CHOICE WELLNESS CORP C|8.45",
        "20260831|42227T105|HCWC|18|HEALTHY CHOICE WELLNESS CORP. |0.24",
    ]
    (row,) = parse_fails(_text(records), ["HCWC"], PUBLIC)
    assert (row["quantity"], row["price"]) == (11090, 8.45)


@pytest.mark.parametrize("text", [
    "",
    _text().replace("QUANTITY (FAILS)", "NEW FAILS"),
    _text(count=99),
    "\n".join([HEADER, *RECORDS]),
])
def test_parse_rejects_changed_or_incomplete_file(text):
    with pytest.raises(ValueError):
        parse_fails(text, UNIVERSE, PUBLIC)


async def test_collect_is_idempotent(run):
    page = _page("cnsfails202611b.zip")
    files = {"cnsfails202611b.zip": _zip(_text())}
    first = await run(page, files)
    assert first.success and first.records_collected == 3
    second = await run(page, files)
    assert second.success and second.records_collected == 0
    with get_session() as s:
        assert s.query(FailToDeliver).count() == 3


async def test_new_universe_member_gets_rows_from_a_file_already_read(run):
    page = _page("cnsfails202611b.zip")
    files = {"cnsfails202611b.zip": _zip(_text())}
    await run(page, files)
    with get_session() as s:
        s.add(StockCandidate(ticker="ZZTOP", in_universe=True))
    assert (await run(page, files)).records_collected == 1


async def test_bad_file_is_reported_and_the_other_file_is_kept(run):
    result = await run(
        _page("cnsfails202611b.zip", "cnsfails202611a.zip"),
        {"cnsfails202611b.zip": b"not a zip", "cnsfails202611a.zip": _zip(_text())},
    )
    assert not result.success and "202611b" in result.errors[0]
    assert result.records_collected == 3


async def test_failures_with_no_data(run):
    assert not (await run("<html>new layout</html>", {})).success
    missing = await run(_page("cnsfails202611b.zip"), {})
    assert not missing.success and "404" in missing.errors[0]
    other = _zip(_text([RECORDS[2]]))
    unmatched = await run(_page("cnsfails202611b.zip"), {"cnsfails202611b.zip": other})
    assert not unmatched.success
    with get_session() as s:
        s.query(StockCandidate).delete()
    empty = await run(_page("cnsfails202611b.zip"), {})
    assert "universe is empty" in empty.errors[0]


async def test_query_has_no_lookahead(run):
    await run(_page("cnsfails202611b.zip"), {"cnsfails202611b.zip": _zip(_text())})
    with get_session() as s:
        assert get_fails_to_deliver(s, "AAPL", as_of=PUBLIC) == []
        rows = get_fails_to_deliver(s, "AAPL", as_of=date(2026, 12, 16))
        assert [r.quantity for r in rows] == [1200, 1500]
        assert get_fails_to_deliver(s, "AAPL", as_of=date(2026, 12, 16), days=5) == []
