"""Tests for the option summary collector. Fakes are built from the SDK's own models."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select

pytest.importorskip("public_api_sdk")
from public_api_sdk import OptionChainResponse, OptionExpirationsResponse, Quote  # noqa: E402

from investment_monitor.collectors.options import (  # noqa: E402
    Contract,
    OptionsCollector,
    estimate_gex,
    parse_contract,
    select_expirations,
    summarize,
)
from investment_monitor.config import Settings  # noqa: E402
from investment_monitor.storage import get_session, init_db  # noqa: E402
from investment_monitor.storage.options_models import (  # noqa: E402
    OptionsSummary,
    get_iv_rank,
    get_options_summary,
    replace_options_summaries,
)

TODAY = date(2026, 12, 21)  # a Monday
NOW = datetime(2026, 12, 21, 15, 45, tzinfo=ZoneInfo("America/New_York"))
TRADED = "2026-12-21T20:40:00Z"
EXPIRY = TODAY + timedelta(days=30)


def raw_option(side="C", strike="100", *, expiry=EXPIRY, root="ACME", iv="0.40", **over) -> dict:
    greeks = {"delta": "0.5" if side == "C" else "-0.5", "gamma": "0.02", "impliedVolatility": iv}
    return {
        "instrument": {
            "symbol": f"{root}{expiry:%y%m%d}{side}{int(float(strike) * 1000):08d}",
            "type": "OPTION",
        },
        "outcome": "SUCCESS", "last": "4.5", "lastTimestamp": TRADED,
        "bid": "4.4", "ask": "4.6", "volume": 200, "openInterest": 1000,
        "optionDetails": {"greeks": greeks, "strikePrice": strike, "midPrice": "4.5"},
        **over,
    }


def parsed(**over) -> Contract | None:
    return parse_contract(Quote(**raw_option(**over)), is_call=True, expiration=EXPIRY, today=TODAY)


def contract(is_call=True, *, days=30, strike=100.0, **over) -> Contract:
    values = {"volume": 200, "open_interest": 1000, "iv": 0.4, "delta": 0.5, "gamma": 0.02}
    return Contract(is_call=is_call, expiration=TODAY + timedelta(days=days), strike=strike,
                    **{**values, **over})


# -- one contract -------------------------------------------------------------


def test_contract_reads_the_sdk_quote():
    assert parsed() == contract()


def test_volume_from_an_earlier_day_is_zero_today():
    assert parsed(lastTimestamp="2026-12-18T20:00:00Z").volume == 0


def test_missing_values_are_none_not_zero():
    c = parsed(volume=None, openInterest=None, lastTimestamp=None, optionDetails=None)
    assert (c.volume, c.open_interest, c.iv, c.gamma) == (None, None, None, None)
    assert parsed(lastTimestamp=None).volume is None


@pytest.mark.parametrize("quote", [{"bid": None}, {"bid": "0"}, {"ask": None}])
def test_greeks_without_a_two_sided_quote_are_not_used(quote):
    c = parsed(**quote)
    assert (c.iv, c.delta, c.gamma) == (None, None, None)
    assert c.open_interest == 1000


def test_zero_iv_is_missing():
    assert parsed(iv="0").iv is None


def test_failed_quotes_and_adjusted_contracts_are_skipped():
    assert parsed(outcome="UNKNOWN") is None
    assert parsed(root="ACME1") is None
    assert parsed(root="BRK.B") is not None


# -- expirations --------------------------------------------------------------


def test_expirations_front_two_target_pair_and_monthly():
    weekly = [date(2026, 12, 21), date(2026, 12, 24)] + [
        date(2026, 12, 31) + timedelta(days=d) for d in (0, 8, 15, 22, 29, 36, 50)
    ]
    assert select_expirations(weekly, TODAY) == [
        date(2026, 12, 24), date(2026, 12, 31),
        date(2027, 1, 15),  # monthly, and the last one inside 30 days
        date(2027, 1, 22),
    ]


def test_monthly_moves_to_thursday_on_good_friday():
    # 2025-04-18 was Good Friday, so April's monthly options expired on the Thursday.
    days = [date(2025, 4, d) for d in (2, 4, 11, 17, 25)] + [date(2025, 5, 9)]
    assert date(2025, 4, 17) in select_expirations(days, date(2025, 4, 1))


# -- summary ------------------------------------------------------------------


def test_volumes_ratios_and_unusual_activity():
    s = summarize([
        contract(volume=500, open_interest=100),  # unusual
        contract(volume=300, open_interest=900),
        contract(volume=5, open_interest=0),  # too small to count
        contract(False, volume=402, open_interest=500),
        contract(False, volume=None, open_interest=None),
    ], 100, TODAY)
    assert (s["call_volume"], s["put_volume"]) == (805, 402)
    assert (s["call_open_interest"], s["put_open_interest"]) == (1000, 500)
    assert s["put_call_volume_ratio"] == pytest.approx(402 / 805)
    assert s["put_call_oi_ratio"] == 0.5
    assert s["unusual_contracts"] == 1
    assert s["unusual_share"] == pytest.approx(1 / 3)


def test_no_data_gives_none_for_every_figure():
    blank = {"volume": None, "open_interest": None, "iv": None, "delta": None, "gamma": None}
    s = summarize([contract(**blank), contract(False, **blank)], 100, TODAY)
    assert set(s.values()) == {None}


def test_ratio_is_none_when_calls_did_not_trade():
    s = summarize([contract(volume=0), contract(False)], 100, TODAY)
    assert s["call_volume"] == 0
    assert s["put_call_volume_ratio"] is None


def test_iv_interpolates_total_variance_to_30_days():
    s = summarize([contract(days=20, iv=0.5), contract(days=40, iv=0.3)], 100, TODAY)
    assert s["atm_iv_30d"] == pytest.approx(((0.25 * 20 + 0.09 * 40) / 2 / 30) ** 0.5)


def test_iv_needs_an_expiration_near_30_days_and_a_strike_near_the_price():
    assert summarize([contract(days=4)], 100, TODAY)["atm_iv_30d"] is None
    assert summarize([contract(days=25)], 100, TODAY)["atm_iv_30d"] == 0.4
    assert summarize([contract(strike=120)], 100, TODAY)["atm_iv_30d"] is None


@pytest.mark.parametrize("unit", [1, 100])
def test_iv_and_skew_are_fractions_for_both_units(unit):
    s = summarize([
        contract(iv=0.38 * unit),
        contract(False, iv=0.42 * unit, delta=-0.5),
        contract(False, strike=92, iv=0.47 * unit, delta=-0.27),
        contract(False, strike=80, iv=0.60 * unit, delta=-0.05),
    ], 100, TODAY)
    assert s["atm_iv_30d"] == pytest.approx(0.40)
    assert s["put_skew_25d"] == pytest.approx(0.07)


def test_gex_formula_and_sign():
    gex, coverage = estimate_gex(
        [contract(gamma=0.02, open_interest=1000), contract(False, gamma=0.03, open_interest=500)],
        50,
    )
    # (0.02 x 1000 - 0.03 x 500) x 100 shares x 50^2 x 1%
    assert gex == pytest.approx(12_500)
    assert coverage == 1


def test_gex_is_none_when_one_side_has_no_gamma():
    gex, coverage = estimate_gex([contract(), contract(False, gamma=None)], 100)
    assert gex is None
    assert coverage == 0.5


# -- collector ----------------------------------------------------------------


class FakeClient(SimpleNamespace):
    """Has the three read methods only, so any other SDK call raises AttributeError."""

    def __init__(self, *, chain=None, quotes=None, broken=()):
        super().__init__(calls=[], chain=chain, quotes=quotes or {}, broken=broken)

    def get_quotes(self, instruments):
        self.calls.append("quotes")
        return [
            Quote(**{
                "instrument": {"symbol": i.symbol, "type": "EQUITY"}, "outcome": "SUCCESS",
                "last": "100", "lastTimestamp": TRADED, **self.quotes,
            })
            for i in instruments
        ]

    def get_option_expirations(self, request):
        self.calls.append(f"expirations {request.instrument.symbol}")
        if request.instrument.symbol in self.broken:
            raise ConnectionError("url: /marketdata/SECRET-ACCOUNT/option-expirations")
        return OptionExpirationsResponse(
            baseSymbol=request.instrument.symbol, expirations=[EXPIRY.isoformat()]
        )

    def get_option_chain(self, request):
        self.calls.append(f"chain {request.instrument.symbol} {request.expiration_date}")
        calls, puts = self.chain or ([raw_option("C")], [raw_option("P")])
        return OptionChainResponse(
            baseSymbol=request.instrument.symbol, calls=calls, puts=puts
        )


async def run(tmp_path, client, tickers, now=NOW):
    init_db(tmp_path / "t.db")
    with get_session() as s:
        result = await OptionsCollector(s, Settings(_env_file=None), client).collect_all(
            tickers, now=now
        )
    with get_session() as s:
        rows = list(s.scalars(select(OptionsSummary).order_by(OptionsSummary.ticker)))
        s.expunge_all()
    return result, rows


async def test_collect_stores_one_row_per_ticker_and_is_idempotent(tmp_path):
    client = FakeClient()
    await run(tmp_path, client, ["ACME", "BRK-B"])
    assert client.calls == [
        "quotes", "expirations ACME", "chain ACME 2027-01-20",
        "expirations BRK.B", "chain BRK.B 2027-01-20",
    ]
    result, rows = await run(tmp_path, client, ["acme", "ACME", "BRK-B"])
    assert result.success and result.records_collected == 2
    assert [r.ticker for r in rows] == ["ACME", "BRK-B"]
    assert rows[0].as_of == TODAY
    assert rows[0].collected_at == datetime(2026, 12, 21, 20, 45)
    assert (rows[0].call_volume, rows[0].atm_iv_30d) == (200, 0.4)


@pytest.mark.parametrize("now", [NOW.replace(hour=9, minute=15), NOW.replace(day=25)])
async def test_closed_market_makes_no_calls(tmp_path, now):
    client = FakeClient()
    result, rows = await run(tmp_path, client, ["ACME"], now=now)
    assert result.success and rows == [] and client.calls == []


async def test_one_bad_ticker_does_not_fail_the_run_or_leak_the_account(tmp_path):
    result, rows = await run(tmp_path, FakeClient(broken=("BAD",)), ["ACME", "BAD"])
    assert result.success and len(rows) == 1
    assert result.errors == ["BAD: ConnectionError"]


async def test_source_failures_are_reported(tmp_path):
    result, _ = await run(tmp_path, FakeClient(broken=("ACME",)), ["ACME"])
    assert not result.success
    stale = FakeClient(quotes={"lastTimestamp": "2026-12-18T21:00:00Z"})
    result, _ = await run(tmp_path, stale, ["ACME"])
    assert not result.success and result.errors == ["ACME: no price from today"]


async def test_a_figure_absent_everywhere_is_a_failure(tmp_path):
    chain = ([raw_option("C", openInterest=None)], [raw_option("P", openInterest=None)])
    result, rows = await run(tmp_path, FakeClient(chain=chain), ["ACME"])
    assert not result.success and "no ticker has call_open_interest" in result.errors
    assert rows[0].put_open_interest is None


# -- queries ------------------------------------------------------------------


def _store_days(session, ivs):
    """One row per calendar day, the last one on TODAY."""
    replace_options_summaries(session, [
        OptionsSummary(
            ticker="ACME", as_of=(day := TODAY - timedelta(days=len(ivs) - 1 - n)),
            collected_at=datetime(day.year, day.month, day.day, 20, 45),
            expirations=1, underlying_price=100, atm_iv_30d=iv,
        )
        for n, iv in enumerate(ivs)
    ])
    session.flush()


def test_iv_rank_needs_60_days_with_an_iv(tmp_path):
    at = NOW.astimezone(timezone.utc).replace(tzinfo=None)
    init_db(tmp_path / "t.db")
    with get_session() as s:
        _store_days(s, [None] * 5 + [0.2, 0.6] + [0.4] * 56 + [0.3])
        assert get_iv_rank(s, "ACME", known_at=at) is None  # 59 days
        _store_days(s, [0.2, 0.6] + [0.4] * 57 + [0.3])
        assert get_iv_rank(s, "ACME", known_at=at) == pytest.approx(25)
        _store_days(s, [0.2, 0.6] + [0.4] * 57 + [None])
        assert get_iv_rank(s, "ACME", known_at=at) is None


def test_reader_has_no_lookahead_and_drops_old_rows(tmp_path):
    init_db(tmp_path / "t.db")
    with get_session() as s:
        _store_days(s, [0.3, 0.4])
        morning = datetime(2026, 12, 21, 15, 30)
        assert get_options_summary(s, "ACME", known_at=morning).as_of == date(2026, 12, 20)
        later = morning + timedelta(days=10)
        assert get_options_summary(s, "ACME", known_at=later) is None
