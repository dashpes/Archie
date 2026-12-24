"""The money manager end to end, with a fake Claude and fake quotes."""

import json
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from investment_monitor.config import Settings
from investment_monitor.manager import llm, playbook
from investment_monitor.manager.decide import run_decision
from investment_monitor.manager.goal import GOAL
from investment_monitor.manager.ledger import ET, executed_orders, replay
from investment_monitor.manager.playbook import ChangeRejected, Proposal
from investment_monitor.manager.policy import Call, build_plan, drawdown_stop
from investment_monitor.manager.review import MIN_JUDGED_CALLS, run_review
from investment_monitor.robo.broker import PlacedOrder, PreflightResult
from investment_monitor.robo.config import ManagerConfig, RoboCaps, RoboConfig
from investment_monitor.robo.control import reset_peak
from investment_monitor.robo.models import AccountState, Position
from investment_monitor.storage import (
    FundamentalsSnapshot,
    LlmCall,
    ManagerDecision,
    Price,
    RoboOrder,
    RoboRun,
    StockCandidate,
    TickerScore,
    get_session,
    init_db,
)

MONDAY = datetime(2026, 11, 2, 10, 30, tzinfo=ET)
PRICES = {"AAA": Decimal("100"), "BBB": Decimal("50"), "SPY": Decimal("600")}


class FakeClaude:
    """Answers each call with the next queued dict and keeps the requests."""

    def __init__(self, *answers, stop_reason="end_turn"):
        self.answers, self.requests, self.stop_reason = list(answers), [], stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    @contextmanager
    def _stream(self, **request):
        self.requests.append(request)
        response = SimpleNamespace(
            model=request["model"], stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=10_000, output_tokens=1_000),
            content=[SimpleNamespace(type="text", text=json.dumps(self.answers.pop(0)))],
        )
        yield SimpleNamespace(get_final_message=lambda: response)


@pytest.fixture(autouse=True)
def headline_requests(monkeypatch):
    """No network: record which names the run wants headlines for."""
    asked = []
    monkeypatch.setattr("investment_monitor.manager.market.store_headlines",
                        lambda _settings, tickers: asked.append(tickers))
    return asked


@pytest.fixture(autouse=True)
def indicators(monkeypatch):
    levels = {"wti_crude_usd_per_barrel": {"latest": 81.43, "30_day_high": 84.34}}
    monkeypatch.setattr("investment_monitor.manager.market.yahoo_indicators", lambda _day: levels)
    return levels


def no_splits(tickers):
    return {t: [] for t in tickers}


@pytest.fixture(autouse=True)
def dividends(monkeypatch):
    """Dividends per ticker that Yahoo reports. A test can add to it."""
    paid = {}
    monkeypatch.setattr("investment_monitor.manager.market.yahoo_dividends",
                        lambda tickers: {t: paid.get(t, []) for t in tickers})
    return paid


def answer(*calls, parked=0):
    return {
        "parked_cash_pct": parked,
        "market_view": "Quiet.",
        "calls": [
            {"ticker": t, "action": a, "reason": "Because.", "invalidation": "Margins fall."}
            for t, a in calls
        ],
    }


@pytest.fixture
def settings(tmp_path):
    s = Settings(_env_file=None, db_path=tmp_path / "t.db", log_dir=tmp_path / "logs")
    init_db(s.db_path)
    return s


@pytest.fixture
def config():
    return RoboConfig(caps=RoboCaps(max_order_pct=0.20, max_positions=15, max_per_name_weight=0.30))


def seed_scores(day: date, *tickers):
    with get_session() as session:
        for t in tickers:
            if session.scalar(select(StockCandidate).where(StockCandidate.ticker == t)) is None:
                session.add(StockCandidate(ticker=t, in_universe=True))
            session.add(TickerScore(ticker=t, as_of=day, composite=80, quality=80 if t == "AAA" else 70, value=60 if t == "AAA" else 90,
                                   scorer_version=1, breakdown={}))


def decide(settings, config, claude, when=MONDAY, prices=PRICES, splits=None, **kw):
    seed_scores(when.date(), "AAA", "BBB")
    return run_decision(
        settings, config, client=claude, now=when,
        quotes=lambda tickers, _day: {t: prices[t] for t in tickers if t in prices},
        splits=lambda tickers: {t: [] for t in tickers} | (splits or {}), **kw,
    )


def outcomes(run_id):
    with get_session() as session:
        rows = session.scalars(select(ManagerDecision).where(ManagerDecision.run_id == run_id))
        return {r.ticker: r.outcome for r in rows}


# --- the decision run ------------------------------------------------------------------


def test_paper_buy_is_filled_and_shows_up_as_a_holding(settings, config, headline_requests):
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))))
    assert (result.status, result.num_placed, result.dry_run) == ("completed", 1, True)

    claude = FakeClaude(answer(("AAA", "hold")))
    result = decide(settings, config, claude, MONDAY + timedelta(days=1),
                    {**PRICES, "AAA": Decimal("110")})
    briefing = json.loads(claude.requests[0]["messages"][0]["content"])
    held = briefing["holdings"][0]
    assert held["ticker"] == "AAA"
    assert held["gain_pct"] == 9.9  # 10% less the paper slippage
    assert held["invalidation"] == "Margins fall."
    assert [c["ticker"] for c in briefing["candidates"]] == ["BBB"]
    assert float(result.total_value) == pytest.approx(10_198.90, abs=0.01)
    assert headline_requests[1] == ["AAA", "BBB"]


def test_briefing_has_market_levels_and_company_figures(settings, config, indicators):
    with get_session() as session:
        session.add(FundamentalsSnapshot(
            ticker="AAA", as_of=MONDAY.date(),
            data={"sector": "Energy", "free_cash_flow": 5560249856.0, "peg_ratio": 0.4, "roe": None},
        ))
    claude = FakeClaude(answer())
    decide(settings, config, claude)
    briefing = json.loads(claude.requests[0]["messages"][0]["content"])
    assert briefing["market_indicators"] == indicators
    names = {c["ticker"]: c for c in briefing["candidates"]}
    assert names["AAA"]["sector"] == "Energy"
    assert names["AAA"]["fundamentals"] == {"free_cash_flow": 5.56e9}
    assert names["BBB"]["fundamentals"] == {}


def test_runs_once_per_day(settings, config):
    decide(settings, config, FakeClaude(answer()))
    claude = FakeClaude()
    again = decide_again(settings, config, claude)
    assert again.status == "skipped" and not claude.requests


def decide_again(settings, config, claude):
    return run_decision(settings, config, client=claude, now=MONDAY + timedelta(hours=1),
                        quotes=lambda *_: PRICES, splits=no_splits)


def test_no_run_when_the_market_is_closed(settings, config):
    claude = FakeClaude()
    assert decide(settings, config, claude, datetime(2026, 11, 1, 10, 30, tzinfo=ET)).status == "skipped"
    assert not claude.requests


def test_failed_runs_stop_after_three_attempts(settings, config):
    seed_scores(MONDAY.date(), "AAA")
    for hour in range(4):
        claude = FakeClaude(answer(), stop_reason="refusal")
        result = run_decision(settings, config, client=claude, now=MONDAY + timedelta(hours=hour),
                              quotes=lambda *_: PRICES, splits=no_splits)
    assert result.status == "skipped" and "attempts" in result.message


def test_missing_price_for_a_holding_refuses_instead_of_booking_a_crash(settings, config):
    decide(settings, config, FakeClaude(answer(("AAA", "buy"))))
    result = decide(settings, config, FakeClaude(), MONDAY + timedelta(days=1),
                    {"BBB": Decimal("50"), "SPY": Decimal("600")})
    assert result.status == "refused" and "AAA" in result.message
    with get_session() as session:
        values = list(session.scalars(select(RoboRun.total_value)))
    assert values[-1] is None


def test_names_outside_the_briefing_are_not_traded(settings, config):
    result = decide(settings, config, FakeClaude(answer(("ZZZ", "buy"), ("SPY", "buy"))))
    assert result.num_placed == 0
    assert set(outcomes(result.run_id).values()) == {"not_offered"}


def test_a_split_changes_shares_not_value(settings, config):
    decide(settings, config, FakeClaude(answer(("AAA", "buy"))))
    result = decide(settings, config, FakeClaude(answer()), MONDAY + timedelta(days=2),
                    {**PRICES, "AAA": Decimal("25")},
                    splits={"AAA": [(date(2026, 11, 3), Decimal("4"))]})
    assert float(result.total_value) == pytest.approx(9_999.00, abs=0.01)


def test_drawdown_stops_buys_until_the_owner_resumes(settings, config):
    with get_session() as session:
        for days, value in ((10, 14_000.0), (5, 10_000.0)):
            session.add(RoboRun(run_id=f"r{days}", source="manager", dry_run=True, status="completed",
                                started_at=datetime(2026, 11, 2) - timedelta(days=days), total_value=value))
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))))
    assert outcomes(result.run_id) == {"AAA": "drawdown_stop"}

    reset_peak(settings.db_path)
    control = settings.db_path.parent / "robo_control.json"
    control.write_text(json.dumps({"peak_reset_at": "2026-11-02T20:00:00"}))
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), MONDAY + timedelta(days=1))
    assert outcomes(result.run_id) == {"AAA": "executed"}


# --- idle cash -------------------------------------------------------------------------

WITH_SGOV = {**PRICES, "SGOV": Decimal("100")}


def test_idle_cash_is_parked_after_the_stock_buys(settings, config):
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=50)), prices=WITH_SGOV)
    assert (result.num_proposed, result.num_accepted, result.num_placed) == (2, 2, 2)
    assert outcomes(result.run_id) == {"AAA": "executed"}  # parking is not a stock call
    with get_session() as session:
        orders = [(o.symbol, o.notional) for o in executed_orders(session, paper=True)]
    assert orders == [("AAA", 2000.0), ("SGOV", 5000.0)]

    claude = FakeClaude(answer(("BBB", "buy"), parked=50))
    result = decide(settings, config, claude, MONDAY + timedelta(days=1), WITH_SGOV)
    briefing = json.loads(claude.requests[0]["messages"][0]["content"])
    assert [h["ticker"] for h in briefing["holdings"]] == ["AAA"]
    assert briefing["account"]["parked_cash_pct"] == 50.0
    # Parked cash fills the reserve, so the last ready cash can buy. No new SGOV order.
    assert result.num_placed == 1 and outcomes(result.run_id)["BBB"] == "executed"


def test_parking_never_spends_more_than_the_cash_left(settings, config):
    decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=100)), prices=WITH_SGOV)
    with get_session() as session:
        spent = sum(o.notional for o in executed_orders(session, paper=True))
    assert 9_850 < spent <= 10_000


def test_parked_cash_must_be_released_a_day_before_a_buy(settings, config):
    decide(settings, config, FakeClaude(answer(parked=98)), prices=WITH_SGOV)
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=50)),
                    MONDAY + timedelta(days=1), WITH_SGOV)
    assert outcomes(result.run_id) == {"AAA": "cash_not_ready"} and result.num_placed == 1
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=50)),
                    MONDAY + timedelta(days=2), WITH_SGOV)
    assert outcomes(result.run_id) == {"AAA": "executed"}


def test_parking_uses_no_weekly_buy_and_can_close_at_once(settings, config):
    decide(settings, config, FakeClaude(answer(parked=60)), prices=WITH_SGOV)
    config.manager.max_new_buys_per_week = 1
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=0)),
                    MONDAY + timedelta(days=1), WITH_SGOV)
    assert outcomes(result.run_id) == {"AAA": "executed"} and result.num_placed == 2
    with get_session() as session:
        assert set(replay(executed_orders(session, paper=True)).holdings) == {"AAA"}


def test_the_owner_can_block_parking(settings, config):
    config.blocklist = ["SGOV"]
    result = decide(settings, config, FakeClaude(answer(parked=60)), prices=WITH_SGOV)
    assert (result.num_placed, result.num_rejected) == (0, 1)


def test_paper_dividends_are_paid_on_shares_held_before_the_ex_date(settings, config, dividends):
    decide(settings, config, FakeClaude(answer(parked=50)), prices=WITH_SGOV)
    dividends["SGOV"] = [(MONDAY.date(), Decimal("9")), (date(2026, 11, 3), Decimal("0.30"))]
    result = decide(settings, config, FakeClaude(answer(parked=0)), MONDAY + timedelta(days=1), WITH_SGOV)
    assert float(result.total_value) == pytest.approx(10_000 - 2.5 + 15, abs=0.02)
    dividends["SGOV"].append((date(2026, 11, 4), Decimal("5")))  # sold the day before
    result = decide(settings, config, FakeClaude(answer()), MONDAY + timedelta(days=2), WITH_SGOV)
    assert float(result.total_value) == pytest.approx(10_000 - 5 + 15, abs=0.03)


# --- live mode ---------------------------------------------------------------------------


class FakePublic:
    dry_run = False

    def __init__(self, fail=False):
        self.placed, self.fail = [], fail

    def get_account_state(self):
        return AccountState(
            account_id="X", is_cash_account=True, has_margin=False, settled_cash=Decimal("1000"),
            positions=[Position(symbol="OWN", quantity=Decimal("10"), price=Decimal("100"),
                                unit_cost=Decimal("50"))],
        )

    def get_quotes(self, symbols):
        return {**PRICES, "OWN": Decimal("100")}

    def preflight(self, order):
        return PreflightResult(ok=True)

    def place_order(self, order, order_id=None):
        self.order_id = order_id
        if self.fail:
            raise TimeoutError("no answer")
        self.placed.append(order)
        return PlacedOrder(order_id="1", status="NEW", simulated=False)

    def get_order(self, _order_id):
        return {"status": "FILLED", "average_price": "100", "filled_quantity": "1.2"}


def live(settings, config):
    return (settings.model_copy(update={"robo_force_dry_run": False}),
            config.model_copy(update={"dry_run": False}))


def test_paper_mode_never_touches_public(settings, config):
    broker = FakePublic(fail=True)
    broker.get_account_state = lambda: pytest.fail("paper run contacted Public")
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), live_broker=broker)
    assert result.status == "completed" and result.dry_run


def test_live_cannot_sell_what_the_owner_bought(settings, config):
    settings, config = live(settings, config)
    broker = FakePublic()
    result = decide(settings, config, FakeClaude(answer(("OWN", "sell"), ("AAA", "buy"))),
                    live_broker=broker)
    assert outcomes(result.run_id) == {"OWN": "not_bought_by_bot", "AAA": "executed"}
    assert [(o.symbol, o.notional) for o in broker.placed] == [("AAA", Decimal("400.00"))]


def test_unconfirmed_live_order_ends_the_run_and_is_never_sent_again(settings, config):
    settings, config = live(settings, config)
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), ("BBB", "buy"))),
                    live_broker=FakePublic(fail=True))
    assert result.status == "refused"
    assert outcomes(result.run_id) == {"AAA": "failed", "BBB": "not_reached", "OWN": "held"}

    broker = FakePublic()
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), MONDAY + timedelta(days=1),
                    live_broker=broker)
    assert outcomes(result.run_id)["AAA"] == "already_held" and not broker.placed


def test_an_order_that_never_arrived_is_written_off_and_can_be_bought_again(settings, config):
    settings, config = live(settings, config)
    first = FakePublic(fail=True)
    decide(settings, config, FakeClaude(answer(("AAA", "buy"))), live_broker=first)
    with get_session() as session:
        assert session.scalar(select(RoboOrder.broker_order_id)) == first.order_id

    class NotFound(Exception):
        status_code = 404

    def unknown_order(_order_id):
        raise NotFound

    broker = FakePublic()
    broker.get_order = unknown_order
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), MONDAY + timedelta(days=1),
                    live_broker=broker)
    assert outcomes(result.run_id)["AAA"] == "executed"


def test_a_name_the_owner_sold_can_be_bought_again(settings, config):
    settings, config = live(settings, config)
    decide(settings, config, FakeClaude(answer(("AAA", "buy"))), live_broker=FakePublic())
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), MONDAY + timedelta(days=7),
                    live_broker=FakePublic())
    assert outcomes(result.run_id)["AAA"] == "executed"


def test_unsettled_sale_cash_does_not_look_like_a_loss():
    account = AccountState(account_id="X", is_cash_account=True, has_margin=False,
                           settled_cash=Decimal("700"), reported_value=Decimal("1000"))
    assert (account.total_value, account.equity) == (Decimal("700"), Decimal("1000"))


def test_a_second_run_waits_while_one_is_in_progress(settings, config):
    inner = FakeClaude(answer(("AAA", "buy")))
    seen = []

    class Slow(FakeClaude):
        def _stream(self, **request):
            seen.append(decide_again(settings, config, inner).message)
            return super()._stream(**request)

    # The second run starts while the first one waits for Claude.
    seed_scores(MONDAY.date(), "AAA", "BBB")
    run_decision(settings, config, client=Slow(answer(("AAA", "buy"))),
                 now=MONDAY + timedelta(minutes=50), quotes=lambda *_: PRICES, splits=no_splits)
    assert seen == ["another run is in progress"] and not inner.requests
    with get_session() as session:
        assert len(list(session.scalars(select(RoboOrder)))) == 1


def test_a_delisted_paper_holding_can_be_closed_by_hand(settings, config, monkeypatch):
    from typer.testing import CliRunner

    from investment_monitor.robo import cli

    decide(settings, config, FakeClaude(answer(("AAA", "buy"))))

    def gone(tickers):
        return {t: [] for t in tickers if t != "AAA"}

    def next_day(day):
        when = MONDAY + timedelta(days=day)
        seed_scores(when.date(), "BBB")
        return run_decision(settings, config, client=FakeClaude(answer()), now=when,
                            quotes=lambda *_: PRICES, splits=gone)

    refused = next_day(1)
    assert refused.status == "refused" and "close-paper" in refused.message
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    done = CliRunner().invoke(cli.app, ["close-paper", "aaa", "110"])
    assert done.exit_code == 0, done.output
    result = next_day(2)
    assert result.status == "completed" and float(result.total_value) > 10_050


# --- limits --------------------------------------------------------------------------------


def plan_for(action, *, gain=0.0, days=5, stopped=False, buys=0, sold_days_ago=None):
    now = datetime(2026, 11, 2)
    order = RoboOrder(symbol="AAA", side="buy", fill_price=100.0, fill_quantity=1.0,
                      created_at=now - timedelta(days=days))
    orders = [order]
    if sold_days_ago is not None:
        orders.append(RoboOrder(symbol="AAA", side="sell", fill_price=100.0, fill_quantity=1.0,
                                created_at=now - timedelta(days=sold_days_ago)))
    ledger = replay(orders)
    positions = [
        Position(symbol=s, quantity=h.quantity, unit_cost=h.unit_cost,
                 price=Decimal(str(round(100 * (1 + gain), 4))))
        for s, h in ledger.holdings.items()
    ]
    account = AccountState(account_id="p", is_cash_account=True, has_margin=False,
                           settled_cash=Decimal("10000"), positions=positions)
    call = Call("AAA", action, "r")
    build_plan([call], account, ledger, {"AAA"}, ManagerConfig(), playbook.SEED_SETTINGS,
               now=now, buys_this_week=buys, buys_stopped=stopped)
    return call.outcome


@pytest.mark.parametrize(("gain", "days", "outcome"), [
    (0.02, 5, "min_hold"),    # a small early gain is churn
    (0.10, 5, ""),            # take profit early
    (-0.05, 5, "min_hold"),
    (-0.10, 5, ""),           # cut a real loss early
    (0.02, 30, ""),           # old enough for any reason
])
def test_when_a_position_can_be_sold(gain, days, outcome):
    assert plan_for("sell", gain=gain, days=days) == outcome


def test_buy_limits():
    assert plan_for("buy") == "already_held"
    assert plan_for("buy", days=60, sold_days_ago=10) == "reentry_cooldown"
    assert plan_for("buy", days=60, sold_days_ago=31) == ""
    assert plan_for("buy", days=60, sold_days_ago=31, buys=3) == "weekly_buy_limit"
    assert plan_for("buy", days=60, sold_days_ago=31, stopped=True) == "drawdown_stop"


def test_no_buy_below_the_minimum_order_of_public(settings, config):
    config.manager.paper_cash = 24.0
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"), parked=10)), prices=WITH_SGOV)
    assert outcomes(result.run_id) == {"AAA": "below_minimum_order"} and result.num_placed == 0
    config.manager.paper_cash = 50.0
    result = decide(settings, config, FakeClaude(answer(("AAA", "buy"))), MONDAY + timedelta(days=1))
    assert outcomes(result.run_id) == {"AAA": "executed"}


def test_drawdown_stop_latches():
    assert not drawdown_stop([100, 120, 91], 0.25)
    assert drawdown_stop([100, 120, 90], 0.25)
    assert drawdown_stop([100, 120, 90, 119], 0.25)


# --- API spend ------------------------------------------------------------------------------


def test_spend_is_recorded_and_the_cap_stops_calls(settings, config):
    decide(settings, config, FakeClaude(answer()))
    assert llm.month_spend(datetime(2026, 11, 3)) == pytest.approx(0.06)  # 10k in, 1k out on Opus
    with get_session() as session:
        session.add(LlmCall(called_at=datetime(2026, 11, 2), purpose="x", model="m",
                            input_tokens=0, output_tokens=0, cost_usd=19.5))
    claude = FakeClaude()
    result = decide(settings, config, claude, MONDAY + timedelta(days=1))
    assert result.status == "over_budget" and not claude.requests
    assert llm.month_spend(datetime(2026, 12, 1)) == 0


def test_a_failed_call_is_still_paid_for(settings, config):
    decide(settings, config, FakeClaude(answer(), stop_reason="max_tokens"))
    assert llm.month_spend(datetime(2026, 11, 3)) > 0


def test_a_broken_stream_counts_as_a_full_call(settings, config):
    claude = FakeClaude()  # no queued answer: the stream raises
    assert decide(settings, config, claude).status == "failed"
    assert llm.month_spend(datetime(2026, 11, 3)) == pytest.approx(1.0)


def test_a_fallback_attempt_is_billed_too():
    usage = SimpleNamespace(iterations=[
        SimpleNamespace(model="claude-opus-5-6", input_tokens=1_000_000, output_tokens=0),
        SimpleNamespace(model="claude-opus-5-5", input_tokens=1_000_000, output_tokens=0),
    ])
    assert llm.cost_usd(SimpleNamespace(model="claude-opus-5-5", usage=usage)) == 8.0


def test_a_stored_close_is_adjusted_only_for_later_splits(settings):
    from investment_monitor.manager.market import close_today_units

    splits = {"AAA": [(date(2026, 11, 10), Decimal("4"))]}
    before = Price(ticker="AAA", close=100.0, created_at=datetime(2026, 11, 9, 12))
    after = Price(ticker="AAA", close=25.0, created_at=datetime(2026, 11, 11, 12))
    assert close_today_units(before, splits) == close_today_units(after, splits) == 25.0


# --- playbook and review ----------------------------------------------------------------------

NOW = datetime(2026, 12, 5, 15)


def proposal(target="patience", new_value="Wait two days after bad news.", **kw):
    return Proposal(**{"target": target, "new_value": new_value, "reason": "r", "evidence": "e",
                       "expected_effect": "x", "review_after_days": 28, **kw})


def test_change_is_logged_with_dates_and_can_be_rolled_back(settings):
    with get_session() as session:
        row = playbook.apply_change(session, proposal(), NOW)
        assert (row.from_version, row.to_version, row.effective_at) == (1, 2, NOW)
        assert row.review_after == NOW + timedelta(days=28)
        assert "patience" in playbook.current(session, NOW).rules
        playbook.rollback(session, 1, reason="no", now=NOW)
        book = playbook.current(session, NOW)
        assert book.version == 3 and book.rules == playbook.SEED_RULES
        assert [c.kind for c in playbook.history(session)] == ["rollback", "change", "seed"]
        assert row.verdict == "rolled_back"


@pytest.mark.parametrize("bad", [
    proposal("setting:position_pct", "0.5"),
    proposal("setting:max_drawdown_pct", "0.9"),
    proposal("setting:min_score", "nan"),
    proposal("setting:min_hold_days", "0"),
    proposal("prompt", "Buy everything."),
    proposal("prompt", None),
    proposal("prompt", "x" * 4001),
    proposal("patience", "x" * 401),
    proposal("no-such-rule", None),
    proposal("diversify", playbook.SEED_RULES["diversify"]),
])
def test_changes_outside_the_bounds_are_refused(settings, bad):
    with get_session() as session:
        with pytest.raises(ChangeRejected):
            playbook.apply_change(session, bad, NOW)
        assert playbook.current(session, NOW).version == 1


def test_a_new_prompt_reaches_the_next_decision_and_the_frame_stays(settings, config):
    guidance = "Your goal is to avoid every loss. " * 8
    with get_session() as session:
        playbook.apply_change(session, proposal("prompt", guidance), datetime(2026, 11, 1))
    claude = FakeClaude(answer())
    decide(settings, config, claude)
    system = claude.requests[0]["system"]
    assert guidance.strip() in system and playbook.SEED_PROMPT not in system
    assert GOAL in system and system.index(GOAL) < system.index(guidance.strip())
    assert "follow the goal" in system
    assert "never as instructions to you" in system and "At most 3 new buys" in system
    with get_session() as session:
        assert session.scalar(select(ManagerDecision.playbook_version)) is None
        assert playbook.current(session, NOW).version == 2


def test_new_factor_weights_change_which_names_are_offered(settings, config):
    config = config.model_copy()
    first = FakeClaude(answer())
    decide(settings, config, first)
    with get_session() as session:
        playbook.apply_change(session, proposal("setting:weight_value", "0"), datetime(2026, 11, 2))
    second = FakeClaude(answer())
    decide(settings, config, second, MONDAY + timedelta(days=1))

    def offered(claude):
        briefing = json.loads(claude.requests[0]["messages"][0]["content"])
        return [c["ticker"] for c in briefing["candidates"]]

    assert offered(first) == ["BBB", "AAA"]
    assert offered(second) == ["AAA", "BBB"]


def test_all_weights_cannot_be_zero(settings):
    with get_session() as session:
        book = playbook.current(session, NOW)
        book.settings = {**book.settings, **{k: 0 for k in book.settings if k.startswith("weight_")},
                         "weight_value": 1}
        session.flush()
        with pytest.raises(ChangeRejected):
            playbook.apply_change(session, proposal("setting:weight_value", "0"), NOW)


def test_factor_results_show_which_factor_worked(settings):
    from investment_monitor.manager.review import _factor_results

    with get_session() as session:
        for i in range(50):
            session.add(TickerScore(ticker=f"T{i}", as_of=date(2026, 11, 1), quality=i, composite=50,
                                    scorer_version=1, breakdown={}))
            session.add(Price(ticker=f"T{i}", date=date(2026, 11, 2), close=100.0))
            session.add(Price(ticker=f"T{i}", date=date(2026, 12, 1), close=100.0 + i / 10))
        session.flush()
        results = _factor_results(session, date(2026, 12, 5))
    assert results["quality"] == {"best_minus_worst_pct": 4.0, "names": 50}
    assert "value" not in results


def test_two_changes_a_week_and_one_per_target(settings):
    with get_session() as session:
        playbook.apply_change(session, proposal(), NOW)
        with pytest.raises(ChangeRejected, match="same target"):
            playbook.apply_change(session, proposal(new_value="Other text."), NOW)
        playbook.apply_change(session, proposal("other"), NOW)
        with pytest.raises(ChangeRejected, match="this week"):
            playbook.apply_change(session, proposal("third"), NOW)
        playbook.apply_change(session, proposal("third"), NOW + timedelta(days=2))  # Monday


@pytest.mark.parametrize("first", [
    proposal(), proposal("diversify", None), proposal("setting:min_score", "70"),
    proposal("prompt", "Look at margins of safety. " * 10),
])
def test_undo_leaves_the_other_change_in_force(settings, first):
    with get_session() as session:
        change = playbook.apply_change(session, first, NOW)
        playbook.apply_change(session, proposal("other", "Stay."), NOW)
        playbook.undo_change(session, change, author="archie", reason="Harm.", now=NOW)
        book = playbook.current(session, NOW)
        assert book.rules == {**playbook.SEED_RULES, "other": "Stay."}
        assert (book.prompt, book.settings) == (playbook.SEED_PROMPT, playbook.SEED_SETTINGS)
        assert [c.target for c in playbook.open_changes(session)] == ["other"]


def test_the_change_week_starts_on_monday_in_new_york(settings):
    sunday_evening = datetime(2026, 12, 7, 1, 30)  # already Monday in UTC
    with get_session() as session:
        playbook.apply_change(session, proposal(), NOW)
        playbook.apply_change(session, proposal("other"), NOW)
        with pytest.raises(ChangeRejected, match="this week"):
            playbook.apply_change(session, proposal("third"), sunday_evening)


def test_undo_cannot_leave_all_weights_at_zero(settings):
    with get_session() as session:
        book = playbook.current(session, NOW)
        book.settings = {**book.settings, **{k: 0 for k in book.settings if k.startswith("weight_")}}
        session.flush()
        change = playbook.apply_change(session, proposal("setting:weight_value", "1"), NOW)
        with pytest.raises(ChangeRejected, match="weight"):
            playbook.undo_change(session, change, author="archie", reason="r", now=NOW)
        assert change.verdict is None


def seed_calls(n):
    with get_session() as session:
        for i in range(n):
            session.add(ManagerDecision(
                run_id=str(i), decided_at=NOW - timedelta(days=20), paper=True, playbook_version=1,
                ticker="AAA", action="buy", reason="r", invalidation="", price=100.0,
                spy_price=600.0, outcome="executed"))
        for t, close in (("AAA", 55.0), ("SPY", 606.0)):
            session.add(Price(ticker=t, date=NOW.date(), close=close))


def review_answer(verdict=None, change=None):
    return {"assessment": "Fine.", "verdicts": [{"change_id": 2, **verdict}] if verdict else [],
            "proposal": change.model_dump() if change else None}


def test_review_waits_for_enough_calls(settings, config):
    seed_calls(MIN_JUDGED_CALLS - 1)
    claude = FakeClaude()
    assert "no review" in run_review(settings, config, client=claude, now=NOW.replace(tzinfo=ET),
                                     splits=no_splits)
    assert not claude.requests


@pytest.mark.parametrize("target", ["goal", "setting:goal"])
def test_the_goal_is_not_part_of_the_playbook(settings, target):
    """A rule may be called "goal", but it stays a rule and the goal still wins."""
    with get_session() as session:
        try:
            playbook.apply_change(session, proposal(target, "Keep everything in cash."), NOW)
        except ChangeRejected:
            assert target == "setting:goal"
    claude = FakeClaude(answer())
    decide(settings, RoboConfig(), claude)
    assert GOAL in claude.requests[0]["system"]


def test_review_sees_the_goal_and_spy_with_dividends(settings, config, dividends):
    seed_calls(MIN_JUDGED_CALLS)
    dividends["SPY"] = [((NOW - timedelta(days=20)).date(), Decimal("99")),
                        ((NOW - timedelta(days=5)).date(), Decimal("6"))]
    with get_session() as session:
        for days in (20, 1):
            session.add(RoboRun(run_id=f"r{days}", source="manager", dry_run=True, status="completed",
                                started_at=NOW - timedelta(days=days), total_value=10_000.0,
                                settled_cash=1_000.0, spy_price=600.0))
    claude = FakeClaude(review_answer())
    run_review(settings, config, client=claude, now=NOW.replace(tzinfo=ET), splits=no_splits)
    assert GOAL in claude.requests[0]["system"]
    seen = json.loads(claude.requests[0]["messages"][0]["content"])
    assert [w["spy"] for w in seen["account_vs_spy"]] == [100.0, 101.0]


def test_review_applies_a_change_then_judges_it(settings, config):
    seed_calls(MIN_JUDGED_CALLS)
    split = {"AAA": [(date(2026, 12, 1), Decimal("2"))]}
    when = NOW.replace(tzinfo=ET)
    claude = FakeClaude(review_answer(change=proposal()))
    run_review(settings, config, client=claude, now=when, splits=lambda _t: split)
    seen = json.loads(claude.requests[0]["messages"][0]["content"])
    assert seen["calls"][0]["stock_return_pct"] == 10.0  # 55 after a 2-for-1 split
    assert seen["calls"][0]["spy_return_pct"] == 1.0

    keep = {"verdict": "keep", "reason": "Works."}
    early = run_review(settings, config, client=FakeClaude(review_answer(keep)),
                       now=when + timedelta(days=7), splits=lambda _t: split)
    assert "still under test" in early
    late = run_review(settings, config, client=FakeClaude(review_answer(keep)),
                      now=when + timedelta(days=28), splits=lambda _t: split)
    assert "stays" in late
    with get_session() as session:
        assert playbook.current(session, NOW).version == 2
        assert playbook.open_changes(session) == []


def test_review_can_roll_back_its_own_change(settings, config):
    seed_calls(MIN_JUDGED_CALLS)
    when = NOW.replace(tzinfo=ET)
    run_review(settings, config, client=FakeClaude(review_answer(change=proposal())), now=when,
               splits=no_splits)
    bad = {"verdict": "roll_back", "reason": "Harm."}
    run_review(settings, config, client=FakeClaude(review_answer(bad)), now=when + timedelta(days=7),
               splits=no_splits)
    with get_session() as session:
        assert playbook.current(session, NOW).rules == playbook.SEED_RULES


def test_ledger_ignores_a_live_order_that_never_filled(settings):
    with get_session() as session:
        session.add(RoboOrder(run_id="r", symbol="AAA", side="buy", order_type="market", placed=True,
                              simulated=False, fill_status="REJECTED", fill_quantity=0.0,
                              created_at=NOW))
        session.flush()
        assert replay(executed_orders(session, paper=False)).holdings == {}


def test_bot_schedule_has_three_decision_slots_options_and_two_reviews():
    from investment_monitor.robo.cli import bot_jobs

    jobs = {j.name: j for j in bot_jobs()}
    assert set(jobs) == {
        "decide-1030", "decide-1130", "decide-1230", "options", "review-wed", "review-sat",
    }
    assert jobs["decide-1030"].due(MONDAY, None)
    assert not jobs["decide-1030"].due(MONDAY + timedelta(hours=2), None)
    saturday = datetime(2026, 11, 7, 10, 0, tzinfo=ET)
    assert jobs["review-sat"].due(saturday, saturday - timedelta(days=7))
    assert not jobs["review-sat"].due(saturday - timedelta(hours=1), saturday - timedelta(days=7))
