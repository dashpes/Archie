"""Tests for the FINRA short sale volume collector and its ratio query. No network."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import insert, select

from investment_monitor.collectors import finra
from investment_monitor.collectors import short_volume as module
from investment_monitor.collectors.short_volume import (
    ShortVolumeCollector,
    derive_published_at,
    sum_facilities,
    trade_dates,
)
from investment_monitor.config import Settings
from investment_monitor.storage import StockCandidate, get_session, init_db
from investment_monitor.storage.short_volume import ShortVolume, get_short_volume_ratio

TUE = date(2026, 12, 22)
WED = date(2026, 12, 23)
_FACILITIES = {"Q": "NQTRF", "N": "NYTRF", "B": "NCTRF", "O": "ORF"}


def _row(symbol, market, short, exempt, total):
    """One row in the format of the sample response in the FINRA API documents."""
    return {
        "reportingFacilityCode": _FACILITIES[market], "marketCode": market,
        "totalParQuantity": total, "shortParQuantity": short,
        "shortExemptParQuantity": exempt,
        "securitiesInformationProcessorSymbolIdentifier": symbol,
    }


ROWS = [
    _row("AAPL", "B", 1.5, 0, 4), _row("AAPL", "N", 2, 1, 6), _row("AAPL", "Q", 10.25, 3, 30),
    _row("AABB", "O", 7, 0, 9),
    _row("BRK/B", "N", 5, 0, 10), _row("BRK/B", "Q", 6, 2, 20),
]


class FakeFinra:
    """The token and data endpoints, with the paging of the real API."""

    def __init__(self, days):
        self.days = days
        self.total_offset = 0
        self.requested: list[date] = []
        self.requests = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if request.url.host == "ews.fip.finra.org":
            return httpx.Response(200, json={"access_token": "abc"})
        assert request.headers["Authorization"] == "Bearer abc"
        assert request.url.path == "/data/group/otcMarket/name/regShoDaily"
        body = json.loads(request.content)
        [day_filter] = body["compareFilters"]
        assert day_filter["fieldName"] == "tradeReportDate"
        day = date.fromisoformat(day_filter["fieldValue"])
        self.requested.append(day)
        answer = self.days.get(day, [])
        if isinstance(answer, int):
            return httpx.Response(answer)
        if not answer:
            return httpx.Response(204)
        rows = [{**row, "tradeReportDate": day.isoformat()} for row in answer]
        page = rows[body["offset"]:body["offset"] + body["limit"]]
        total = len(rows) + self.total_offset
        return httpx.Response(200, json=page, headers={"record-total": str(total)})


@pytest.fixture
def clock(monkeypatch):
    """Set the time in the collector. The default is Wednesday 2026-12-23, 18:30 ET."""
    def set_time(hour, minute=0):
        class FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 23, hour, minute, tzinfo=tz)

        monkeypatch.setattr(module, "datetime", FixedDatetime)

    set_time(18, 30)
    return set_time


@pytest.fixture
def api(monkeypatch, tmp_path, clock):
    init_db(tmp_path / "t.db")
    with get_session() as s:
        s.add_all(StockCandidate(ticker=t, discovery_source="sp500", in_universe=True)
                  for t in ("AAPL", "BRK-B"))
    fake = FakeFinra({TUE: ROWS, WED: ROWS})
    client = httpx.AsyncClient
    monkeypatch.setattr(
        finra.httpx, "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(fake), **kw),
    )
    monkeypatch.setattr(finra, "PAGE_SIZE", 4)
    monkeypatch.setattr(ShortVolumeCollector, "max_retries", 0)
    return fake


async def _collect(client_id="id", days_back=1):
    with get_session() as s:
        collector = ShortVolumeCollector(
            s, Settings(), client_id=client_id, client_secret="secret"
        )
        return await collector.collect_all(days_back=days_back)


def _stored():
    with get_session() as s:
        return {
            (r.ticker, r.trade_date): (r.short_volume, r.short_exempt_volume, r.total_volume)
            for r in s.scalars(select(ShortVolume))
        }


def test_trade_dates_skip_weekends_and_holidays():
    # Monday after Thanksgiving week: Friday was a half day, Thursday was closed.
    assert trade_dates(date(2026, 11, 30), 2) == [
        date(2026, 11, 30), date(2026, 11, 27), date(2026, 11, 25),
    ]
    assert trade_dates(date(2026, 12, 25), 1) == [date(2026, 12, 24)]


def test_publication_time_is_midnight_eastern_in_utc():
    assert derive_published_at(TUE) == datetime(2026, 12, 23, 5)          # EST
    assert derive_published_at(date(2026, 7, 1)) == datetime(2026, 7, 2, 4)  # EDT


@pytest.mark.parametrize("symbol", ["BRK/B", "BRK.B", "BRK-B", "BRK B", "BRKB"])
def test_each_share_class_format_matches_the_universe(symbol):
    volumes = sum_facilities([_row(symbol, "Q", 1, 0, 2)], ["BRK-B"])
    assert volumes["BRK-B"]["total_volume"] == 2


def test_compact_symbol_is_not_added_to_the_share_class():
    rows = [_row("BRKB", "Q", 100, 0, 100), _row("BRK/B", "Q", 1, 0, 2)]
    assert sum_facilities(rows, ["BRK-B"])["BRK-B"]["total_volume"] == 2


async def test_sums_the_facilities_across_pages_and_stores_the_universe_only(api):
    result = await _collect()
    assert result.success and result.records_collected == 4
    assert api.requested == [WED, WED, TUE, TUE]  # two pages for each day
    assert _stored() == {
        (ticker, day): volumes
        for day in (TUE, WED)
        for ticker, volumes in {"AAPL": (13.75, 4, 40), "BRK-B": (11, 2, 30)}.items()
    }


async def test_second_run_downloads_nothing(api):
    await _collect()
    api.requested.clear()
    result = await _collect()
    assert result.success and result.records_collected == 0 and api.requested == []


@pytest.mark.parametrize("today", [[], ROWS[2:3]])  # absent, or only one facility loaded
async def test_today_not_published_yet_is_not_a_failure(api, today):
    api.days[WED] = today
    result = await _collect()
    assert result.success and {day for _, day in _stored()} == {TUE}


async def test_today_is_not_requested_before_the_posting_deadline(api, clock):
    clock(17, 59)
    assert (await _collect()).success
    assert set(api.requested) == {TUE}


@pytest.mark.parametrize("older", [[], ROWS[2:3]])
async def test_older_absent_day_is_a_failure_but_other_days_are_stored(api, older):
    api.days[TUE] = older
    result = await _collect()
    assert not result.success and "2026-12-22" in result.errors[0]
    assert {day for _, day in _stored()} == {WED}


@pytest.mark.parametrize("break_source, message", [
    (lambda f: setattr(f, "total_offset", 1), "incomplete period"),
    (lambda f: f.days.update({WED: ROWS + ROWS[:1]}), "incomplete period"),
    (lambda f: f.days.update({WED: [{"symbol": "AAPL"}]}), "KeyError"),
    (lambda f: f.days.update({WED: 500}), "HTTPStatusError"),
    (lambda f: f.days.update({WED: [_row("X", m, 1, 0, 2) for m in "QNB"]}), "symbol format"),
])
async def test_a_broken_source_is_a_failure_and_stores_nothing(api, break_source, message):
    break_source(api)
    result = await _collect()
    assert not result.success and message in result.errors[0]
    assert _stored() == {}


async def test_no_credential_is_a_failure_without_a_request(api):
    result = await _collect(client_id="")
    assert not result.success and "not set" in result.errors[0]
    assert api.requests == 0


async def test_empty_universe_is_a_failure(api):
    with get_session() as s:
        for candidate in s.scalars(select(StockCandidate)):
            candidate.in_universe = False
    assert not (await _collect()).success


def _add_days(session, ticker, short_volumes):
    """Store one row for each volume, oldest first, with a total volume of 100."""
    session.execute(insert(ShortVolume), [
        {"ticker": ticker, "trade_date": TUE - timedelta(days=len(short_volumes) - 1 - i),
         "short_volume": v, "short_exempt_volume": 0.0, "total_volume": 100.0,
         "published_at": datetime(2026, 12, 23, 5)}
        for i, v in enumerate(short_volumes)
    ])


def test_ratio_average_uses_the_20_days_before_the_latest(tmp_path):
    init_db(tmp_path / "t.db")
    with get_session() as s:
        _add_days(s, "FULL", [99.0] + [40.0] * 10 + [50.0] * 10 + [70.0])
        _add_days(s, "THIN", [40.0] * 19 + [70.0])
        full = get_short_volume_ratio(s, "FULL")
        thin = get_short_volume_ratio(s, "THIN")
        assert get_short_volume_ratio(s, "NONE") is None
    assert (full.trade_date, full.ratio) == (TUE, 0.7)
    assert full.average == pytest.approx(0.45)
    assert thin.ratio == 0.7 and thin.average is None
