"""Tests for the FINRA short interest collector. No network: httpx uses a mock transport."""

from __future__ import annotations

import json
from datetime import date, timedelta

import httpx
import pytest

from investment_monitor.collectors import finra as finra_module
from investment_monitor.collectors import short_interest as module
from investment_monitor.collectors.short_interest import (
    ShortInterestCollector,
    derive_publication_date,
    parse_row,
)
from investment_monitor.config import Settings
from investment_monitor.storage import get_session, init_db
from investment_monitor.storage.short_interest_models import ShortInterest, get_short_interest

NEW, OLD = date(2026, 11, 30), date(2026, 11, 13)


def _row(symbol, short, previous, volume, days, *, settled=NEW, split=None, revised=None):
    """One row in the format that the API returned on 2026-12-23."""
    return {
        "stockSplitFlag": split, "previousShortPositionQuantity": previous,
        "averageDailyVolumeQuantity": volume, "issueName": "Name",
        "currentShortPositionQuantity": short, "changePreviousNumber": short - previous,
        "accountingYearMonthNumber": int(settled.strftime("%Y%m%d")),
        "settlementDate": settled.isoformat(), "marketClassCode": "NYSE",
        "symbolCode": symbol, "daysToCoverQuantity": days,
        "issuerServicesGroupExchangeCode": "A", "revisionFlag": revised, "changePercent": 0,
    }


AAPL = _row("AAPL", 164838306, 143471087, 47351383, 3.48)
BRKB = _row("BRKB", 200, 100, 50, 4)
AEI = _row("AEI", 22488, 142016, 31753, 1, split="S")
ZZHGF = _row("ZZHGF", 591001, 464001, 0, 999.99)
AAPL_OLD = _row("AAPL", 143471087, 144791472, 51185713, 2.8, settled=OLD)


class FakeFinra:
    """The token, partition and data endpoints, with the paging of the real API."""

    def __init__(self, periods):
        self.periods = periods
        self.total_offset = 0
        self.data_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "ews.fip.finra.org":
            assert request.headers["Authorization"].startswith("Basic ")
            return httpx.Response(200, json={"access_token": "abc"})
        assert request.headers["Authorization"] == "Bearer abc"
        if request.url.path.startswith("/partitions/"):
            return httpx.Response(200, json={"availablePartitions": [
                {"partitions": [d.isoformat()]} for d in self.periods
            ]})
        self.data_calls += 1
        body = json.loads(request.content)
        rows = self.periods[date.fromisoformat(body["compareFilters"][0]["fieldValue"])]
        page = rows[body["offset"]:body["offset"] + body["limit"]]
        total = len(rows) + self.total_offset
        return httpx.Response(200, json=page, headers={"record-total": str(total)})


@pytest.fixture
def finra(monkeypatch, tmp_path):
    init_db(tmp_path / "t.db")
    fake = FakeFinra({OLD: [AAPL_OLD], NEW: [AAPL, AEI, BRKB, ZZHGF]})
    client = httpx.AsyncClient
    monkeypatch.setattr(
        finra_module.httpx, "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(fake), **kw),
    )
    monkeypatch.setattr(finra_module, "PAGE_SIZE", 3)
    monkeypatch.setattr(module, "MAX_PERIOD_AGE", timedelta(days=100_000))
    monkeypatch.setattr(ShortInterestCollector, "max_retries", 0)
    return fake


async def _collect(client_id="id", **kwargs):
    with get_session() as s:
        collector = ShortInterestCollector(
            s, Settings(), client_id=client_id, client_secret="secret"
        )
        return await collector.collect_all(**kwargs)


# Copied from the FINRA 2026 and 2027 short interest reporting dates.
@pytest.mark.parametrize("settled, published", [
    ("2026-11-13", "2026-11-24"), ("2026-11-30", "2026-12-09"), ("2026-12-15", "2026-12-24"),
    ("2026-12-31", "2027-01-12"), ("2027-01-15", "2027-01-27"), ("2027-01-29", "2027-02-09"),
    ("2027-02-12", "2027-02-24"), ("2027-02-26", "2027-03-09"), ("2027-03-15", "2027-03-24"),
    ("2027-03-31", "2027-04-09"), ("2027-04-15", "2027-04-26"), ("2027-04-30", "2027-05-11"),
    ("2027-05-14", "2027-05-25"), ("2027-05-28", "2027-06-09"), ("2027-06-15", "2027-06-25"),
    ("2027-06-30", "2027-07-12"), ("2027-07-15", "2027-07-26"), ("2027-07-30", "2027-08-10"),
    ("2027-08-13", "2027-08-24"), ("2027-08-31", "2027-09-10"), ("2027-09-15", "2027-09-24"),
    ("2027-09-30", "2027-10-11"), ("2027-10-15", "2027-10-26"), ("2027-10-29", "2027-11-09"),
    ("2027-11-15", "2027-11-24"), ("2027-11-30", "2027-12-09"), ("2027-12-15", "2027-12-27"),
    ("2027-12-31", "2028-01-11"),
])
def test_publication_date_matches_the_finra_schedule(settled, published):
    assert derive_publication_date(date.fromisoformat(settled)) == date.fromisoformat(published)


def test_parse_row_removes_the_days_to_cover_placeholder():
    assert parse_row(ZZHGF)["days_to_cover"] is None
    assert parse_row(AAPL)["days_to_cover"] == 3.48


async def test_collects_all_pages_and_a_second_run_adds_nothing(finra):
    first = await _collect()
    assert first.success and first.records_collected == 5
    assert finra.data_calls == 3  # two pages for the new period, one for the old

    second = await _collect()
    assert second.success and second.records_collected == 0
    assert finra.data_calls == 3


async def test_query_accepts_each_share_class_format(finra):
    await _collect()
    with get_session() as s:
        for ticker in ("BRK-B", "BRK.B", "BRK/B", "brkb"):
            assert get_short_interest(s, ticker, as_of=date(2027, 1, 1))[0].shares_short == 200


async def test_query_has_no_lookahead(finra):
    await _collect()
    with get_session() as s:
        def settled(as_of):
            return [r.settlement_date for r in get_short_interest(s, "AAPL", as_of=as_of)]

        assert settled(date(2026, 12, 9)) == [OLD]  # public only after the close
        assert settled(date(2026, 12, 10)) == [NEW, OLD]


async def test_change_is_not_computed_across_a_split(finra):
    await _collect()
    with get_session() as s:
        assert get_short_interest(s, "AEI", as_of=date(2027, 1, 1))[0].change_pct is None
        aapl = get_short_interest(s, "AAPL", as_of=date(2027, 1, 1))[0]
        assert aapl.change_pct == pytest.approx(14.89, abs=0.01)


async def test_a_revision_does_not_change_the_stored_period(finra):
    finra.periods = {OLD: [AAPL_OLD]}
    await _collect()
    finra.periods = {
        OLD: [{**AAPL_OLD, "currentShortPositionQuantity": 1}],
        NEW: [{**AAPL, "previousShortPositionQuantity": 1, "revisionFlag": "R"}],
    }
    await _collect()
    with get_session() as s:
        new, old = get_short_interest(s, "AAPL", as_of=date(2027, 1, 1))
        assert old.shares_short == 143471087
        assert new.previous_shares_short == 1 and new.previous_revised


@pytest.mark.parametrize("break_source, message", [
    (lambda f: setattr(f, "total_offset", 1), "incomplete period"),
    (lambda f: f.periods.update({NEW: []}), "incomplete period"),
    (lambda f: f.periods.update({NEW: [AAPL, AAPL]}), "incomplete period"),
    (lambda f: f.periods.update({NEW: [{"symbol": "AAPL"}]}), "KeyError"),
    (lambda f: f.periods.clear(), "no settlement dates"),
])
async def test_a_broken_source_is_a_failure_and_stores_nothing(finra, break_source, message):
    break_source(finra)
    result = await _collect(periods=1)
    assert not result.success and message in result.errors[0]
    with get_session() as s:
        assert s.query(ShortInterest).count() == 0


async def test_a_stale_source_is_a_failure(finra, monkeypatch):
    monkeypatch.setattr(module, "MAX_PERIOD_AGE", timedelta(days=-100_000))
    result = await _collect()
    assert not result.success and "stale" in result.errors[0]


async def test_no_credential_is_a_failure_without_a_request(finra):
    result = await _collect(client_id="")
    assert not result.success and "not set" in result.errors[0]
    assert finra.data_calls == 0
