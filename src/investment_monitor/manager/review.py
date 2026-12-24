"""The review, twice a week: compare past calls with what happened, and improve the way the
manager decides: its prompt, its rules, or the settings of the decision engine.

Each review can make one change, and a week has at most two. Changes under test overlap,
so each one gets its own verdict and can be undone without the others.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from investment_monitor.broad_collect import BENCHMARK
from investment_monitor.config import Settings
from investment_monitor.manager import llm, market, playbook
from investment_monitor.manager.context import FACTORS
from investment_monitor.manager.goal import GOAL
from investment_monitor.manager.ledger import ET, et_date
from investment_monitor.manager.playbook import SETTING_BOUNDS, ChangeRejected, Proposal
from investment_monitor.robo.config import RoboConfig
from investment_monitor.robo.control import resolve_dry_run
from investment_monitor.robo.notify import notify_note
from investment_monitor.storage import (
    ManagerDecision,
    Price,
    RoboRun,
    TickerScore,
    get_session,
    init_db,
)

# A call is judged only after this many days, and the review starts only once this many
# buy and sell calls (executed or blocked) can be judged.
MIN_AGE_DAYS = 7
MIN_JUDGED_CALLS = 5
_LOOKBACK_DAYS = 180

SYSTEM = """You review the work of an automated portfolio manager twice a week and improve \
how it decides.

{goal}
This goal is fixed and you cannot change it. Improve how the manager reaches it. Do not \
write a prompt or a rule that states another goal, or that limits or softens this one.

Three parts can improve:
- prompt: the guidance text the manager reads before each daily decision.
- rules: short rules that the manager must follow.
- settings: the decision engine. Factor weights, `min_score` and `candidate_count` choose \
which stocks are offered. `position_pct` and `cash_reserve_pct` set the size. The hold, \
take-profit, early-exit and re-entry settings control when it can trade.

You see its buy and sell calls with the return of the stock and of SPY since each call, the \
account value over time, the current prompt, rules and settings, and the change log. \
`factor_results` covers the whole index, not only the calls: for each factor, the return of \
the best-scored fifth minus the worst-scored fifth since the scores were made. \
`ready_cash_pct` leaves out idle cash that is parked in SGOV, a Treasury bill fund. The \
account value and `spy` in `account_vs_spy` include dividends. The returns in `calls` do not.

Find the part that caused a problem before you change it. Bad candidates point to the \
settings. Good candidates with bad calls point to the prompt or the rules. Good calls that \
a limit blocked (`outcome`) point to the settings.

Returns over a few weeks are mostly noise, and the sample is small. Most reviews \
should change nothing. Propose a change only when several calls show the same mistake, and \
name them in `evidence`. Do not fit a rule to one stock or one event. Do not write a rule \
that makes the manager trade more often without strong evidence for it.

First judge each entry in `changes_under_test`, in `verdicts`:
- keep: enough time has passed and the results fit the expected effect.
- roll_back: it made results worse, or the manager's calls show harm from it.
- too_early: the evidence cannot tell yet. Before `review_after`, use this unless the \
change does clear harm.
Several changes can be under test at once. Calls carry the `playbook_version` that was in \
force; use it to tell their effects apart, and say so when you cannot.

You may propose one change, or null. A week has at most {per_week} changes. A target that is \
under test cannot change again until it has a verdict. A change has a `target`:
- "prompt" with the full new guidance text in `new_value`, 200 to {prompt_chars} characters. \
Keep what works and change only what the evidence is about.
- a rule id, existing or new, with the full rule text in `new_value`; null removes the rule. \
At most {max_rules} rules of {max_chars} characters.
- "setting:<name>" with a number in `new_value`. Allowed: {settings}.
It takes effect at once. The goal, the definitions of the calls, the order limits, the drawdown stop and the code are \
outside your reach.

Write `assessment` for the owner of the account: three to six plain sentences on how the \
manager did against SPY, what it got right and wrong, and how sure you can be."""


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    change_id: int
    verdict: Literal["keep", "roll_back", "too_early"]
    reason: str


class ReviewOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assessment: str
    verdicts: list[Verdict]
    proposal: Proposal | None


def run_review(
    settings: Settings, config: RoboConfig, *, client: Any, now: datetime | None = None,
    splits=market.yahoo_splits,
) -> str:
    """Run the review once. Returns a one-line result; raises if Claude gives no answer."""
    init_db(settings.db_path)
    now_et = (now or datetime.now(ET)).astimezone(ET)
    now_utc = now_et.astimezone(timezone.utc).replace(tzinfo=None)
    paper = resolve_dry_run(config, settings, None)

    with get_session() as session:
        calls = _judged_calls(session, paper, now_utc, splits)
        if len(calls) < MIN_JUDGED_CALLS:
            return f"no review: {len(calls)} of {MIN_JUDGED_CALLS} calls can be judged"
        spy_dividends = market.yahoo_dividends([BENCHMARK]).get(BENCHMARK)
        if spy_dividends is None:
            raise RuntimeError("Yahoo gave no dividend data for SPY; the comparison needs it.")
        book = playbook.current(session, now_utc)
        evidence = {
            "date": str(now_et.date()),
            "mode": "paper" if paper else "live",
            "account_vs_spy": _equity(session, paper, spy_dividends),
            "calls": calls,
            "hold_calls": _count_holds(session, paper, now_utc),
            "factor_results": _factor_results(session, now_et.date()),
            "current": {"version": book.version, "prompt": book.prompt, "rules": book.rules,
                        "settings": book.settings},
            "changes_under_test": [_change(c) for c in playbook.open_changes(session)],
            "changes_this_week": playbook.changes_this_week(session, now_utc),
            "change_log": [_change(c) for c in playbook.history(session, 20)],
        }

    limits = config.manager
    answer = llm.ask(
        client, ReviewOut, purpose="review", model=limits.model, effort=limits.review_effort,
        system=SYSTEM.format(
            goal=GOAL,
            per_week=playbook.MAX_CHANGES_PER_WEEK, max_rules=playbook.MAX_RULES, max_chars=playbook.MAX_RULE_CHARS,
            prompt_chars=playbook.MAX_PROMPT_CHARS,
            settings=", ".join(f"{n} from {lo} to {hi}" for n, (lo, hi) in SETTING_BOUNDS.items()),
        ),
        prompt=json.dumps(evidence, separators=(",", ":")),
        budget_usd=limits.monthly_api_budget_usd, now=now_utc,
    )
    with get_session() as session:
        notes = _apply(session, answer, now_utc)
    notify_note(settings, "Strategy Review", [answer.assessment, *notes])
    return " ".join(notes)


def _apply(session: Session, answer: ReviewOut, now: datetime) -> list[str]:
    """Act on the review. Returns one sentence for each thing that happened."""
    notes: list[str] = []
    verdicts = {v.change_id: v for v in answer.verdicts}
    for change in playbook.open_changes(session):
        verdict = verdicts.get(change.id)
        name = f"Change {change.id} ({change.target})"
        if verdict is not None and verdict.verdict == "roll_back":
            try:
                playbook.undo_change(session, change, author="archie", reason=verdict.reason, now=now)
                notes.append(f"{name} is rolled back. {verdict.reason}")
            except ChangeRejected as exc:
                notes.append(f"{name} could not be rolled back: {exc}.")
        elif verdict is not None and verdict.verdict == "keep" and now >= change.review_after:
            playbook.keep_change(session, change, verdict.reason, now)
            notes.append(f"{name} stays. {verdict.reason}")
        else:
            notes.append(f"{name} is still under test.")
    if answer.proposal is not None:
        try:
            row = playbook.apply_change(session, answer.proposal, now)
            notes.append(
                f"Change {row.id} is in force now, as playbook version {row.to_version}. "
                f"{row.target}: from {row.old_value or 'nothing'!r} to "
                f"{row.new_value or 'nothing'!r}. Reason: {row.reason} "
                f"Evidence: {row.evidence} To undo it: "
                f"investment-robo playbook-undo {row.id}"
            )
        except ChangeRejected as exc:
            notes.append(f"A proposed change to {answer.proposal.target} was refused: {exc}.")
    else:
        notes.append("No new change.")
    return notes


def _judged_calls(session: Session, paper: bool, now: datetime, splits) -> list[dict]:
    """Buy and sell calls old enough to judge, with returns to the latest stored close."""
    rows = list(session.scalars(
        select(ManagerDecision).where(
            ManagerDecision.paper.is_(paper),
            ManagerDecision.action != "hold",
            ManagerDecision.price.is_not(None),
            ManagerDecision.decided_at <= now - timedelta(days=MIN_AGE_DAYS),
            ManagerDecision.decided_at >= now - timedelta(days=_LOOKBACK_DAYS),
        ).order_by(ManagerDecision.id)
    ))
    if not rows:
        return []
    split_table = splits([r.ticker for r in rows])
    spy = _last_close(session, BENCHMARK, split_table)
    out = []
    for r in rows:
        last = _last_close(session, r.ticker, split_table)
        # Yahoo drops a delisted name; without its splits the return cannot be trusted.
        if last is None or spy is None or r.ticker not in split_table:
            continue
        # A split between the call and the latest close is not a price move.
        called = et_date(r.decided_at)
        factor = float(market.split_factor(split_table, r.ticker, called))
        out.append({
            "date": str(called), "ticker": r.ticker, "action": r.action, "outcome": r.outcome,
            "reason": r.reason, "playbook_version": r.playbook_version,
            "days_since": (now - r.decided_at).days,
            "stock_return_pct": round((last * factor / r.price - 1) * 100, 1),
            "spy_return_pct": round((spy / r.spy_price - 1) * 100, 1),
        })
    return out


def _factor_results(session: Session, today: date) -> dict:
    """Return spread of each factor over the last four weeks, across all scored names."""
    scored_on = session.scalar(
        select(TickerScore.as_of).where(TickerScore.as_of <= today - timedelta(days=28))
        .order_by(TickerScore.as_of.desc()).limit(1)
    )
    if scored_on is None:
        return {}
    scores = list(session.scalars(select(TickerScore).where(TickerScore.as_of == scored_on)))
    closes: dict[str, list[float]] = {}
    for ticker, close in session.execute(
        select(Price.ticker, Price.close)
        .where(Price.date >= scored_on, Price.ticker.in_([s.ticker for s in scores]))
        .order_by(Price.date)
    ):
        closes.setdefault(ticker, []).append(close)
    # Closes are raw, so a split looks like a large move. Drop those names.
    returns = {t: c[-1] / c[0] - 1 for t, c in closes.items() if len(c) > 1 and c[0] > 0}
    returns = {t: r for t, r in returns.items() if -0.4 < r < 0.8}
    out: dict = {"scores_from": str(scored_on)}
    for factor in FACTORS:
        ranked = sorted(
            (getattr(s, factor), s.ticker) for s in scores
            if getattr(s, factor) is not None and s.ticker in returns
        )
        fifth = len(ranked) // 5
        if fifth < 10:
            continue
        worst = mean(returns[t] for _v, t in ranked[:fifth])
        best = mean(returns[t] for _v, t in ranked[-fifth:])
        out[factor] = {"best_minus_worst_pct": round((best - worst) * 100, 1), "names": len(ranked)}
    return out


def _last_close(session: Session, ticker: str, splits: market.Splits) -> float | None:
    row = session.scalar(
        select(Price).where(Price.ticker == ticker).order_by(Price.date.desc()).limit(1)
    )
    return market.close_today_units(row, splits) if row is not None else None


def _equity(session: Session, paper: bool, spy_dividends: list) -> list[dict]:
    """Account and SPY with dividends, both indexed to 100 at the first run. One point per week."""
    rows = list(session.scalars(
        select(RoboRun).where(
            RoboRun.source == "manager", RoboRun.dry_run.is_(paper),
            RoboRun.total_value.is_not(None), RoboRun.spy_price.is_not(None),
        ).order_by(RoboRun.started_at)
    ))
    if not rows:
        return []
    weekly: dict[tuple[int, int], RoboRun] = {}
    for r in rows:
        weekly[et_date(r.started_at).isocalendar()[:2]] = r
    first = rows[0]

    def spy_value(run: RoboRun) -> float:
        start, end = et_date(first.started_at), et_date(run.started_at)
        paid = sum(float(amount) for day, amount in spy_dividends if start < day <= end)
        return run.spy_price + paid

    return [
        {
            "date": str(et_date(r.started_at)),
            "account": round(r.total_value / first.total_value * 100, 1),
            "spy": round(spy_value(r) / first.spy_price * 100, 1),
            "ready_cash_pct": round(r.settled_cash / r.total_value * 100, 1),
        }
        for r in weekly.values()
    ]


def _count_holds(session: Session, paper: bool, now: datetime) -> dict[str, int]:
    rows = session.scalars(
        select(ManagerDecision.ticker).where(
            ManagerDecision.paper.is_(paper), ManagerDecision.action == "hold",
            ManagerDecision.decided_at >= now - timedelta(days=_LOOKBACK_DAYS),
        )
    )
    return dict(Counter(rows))


def _change(row) -> dict:
    keys = ("id", "kind", "author", "target", "old_value", "new_value", "reason",
            "expected_effect", "verdict", "verdict_reason")
    dates: dict[str, date | None] = {
        "effective": row.effective_at.date(),
        "review_after": row.review_after.date() if row.review_after else None,
    }
    return {k: getattr(row, k) for k in keys} | {k: str(v) if v else None for k, v in dates.items()}
