"""The strategy the manager follows, and the log of every change to it.

The playbook is what the manager can change about itself: the guidance part of its
prompt, a short list of rules, and the bounded settings of the decision engine. The goal
is in ``goal.py`` and the order limits are in ``config/robo.yaml``, which is mounted
read-only. Nothing here can reach them, or the code that enforces the limits.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from investment_monitor.manager.market import ET
from investment_monitor.storage import PlaybookChange, PlaybookVersion

MAX_RULES = 12
MAX_RULE_CHARS = 400
MAX_PROMPT_CHARS = 4000
MAX_CHANGES_PER_WEEK = 2  # calendar week, Monday to Sunday

# setting -> (lowest, highest) value the manager may choose
SETTING_BOUNDS: dict[str, tuple[float, float]] = {
    # Size of a new position, and cash that buys must leave, as fractions of the account.
    "position_pct": (0.05, 0.20),
    "cash_reserve_pct": (0.0, 0.50),
    # Which names are offered as candidates: how many, the lowest score, and how the five
    # factor scores combine (relative weights).
    "candidate_count": (10, 40),
    "min_score": (40, 90),
    "weight_value": (0, 3),
    "weight_growth": (0, 3),
    "weight_quality": (0, 3),
    "weight_momentum": (0, 3),
    "weight_sentiment": (0, 3),
    # A position younger than min_hold_days can only be sold at this gain or this loss.
    # The low ends are above zero so that daily trading stays impossible.
    "min_hold_days": (14, 90),
    "take_profit_min_gain_pct": (0.05, 0.50),
    "early_exit_loss_pct": (0.05, 0.20),
    # Days before a sold name can be bought again.
    "reentry_cooldown_days": (14, 90),
}

SEED_SETTINGS: dict[str, float] = {
    "position_pct": 0.20,
    "cash_reserve_pct": 0.05,
    "candidate_count": 25,
    "min_score": 60,
    "weight_value": 1,
    "weight_growth": 1,
    "weight_quality": 1,
    "weight_momentum": 1,
    "weight_sentiment": 1,
    "min_hold_days": 30,
    "take_profit_min_gain_pct": 0.10,
    "early_exit_loss_pct": 0.10,
    "reentry_cooldown_days": 30,
}
SEED_PROMPT = """\
Look for the largest gains that the data supports: fast growth, strong momentum, and good \
businesses at a wrong price. A volatile stock is fine when the expected gain pays for it. \
Being aggressive means owning better ideas, not trading more often. An earlier version of \
this system traded almost daily, never took its profits, and lost to its own churn. Do not \
repeat that.

Go through the holdings first. For each one, compare the reason you bought it with what \
the briefing says now. For every holding with a gain, ask whether to take the profit now; \
`below_high_since_purchase_pct` shows how much of the best price has been given back.

Then look at the candidates. Compare each one with the weakest holding and with cash. Buy \
only when you can say why the market price is wrong or why the business will be worth more."""
SEED_RULES = {
    "hold-by-default": (
        "Hold unless there is a specific new fact. A price move or a small score change "
        "alone is not a reason to trade."
    ),
    "upside-first": (
        "Buy the names with the largest expected gain. Each one needs strong growth or "
        "momentum, or a clear mispricing, and a business that can survive a bad year."
    ),
    "corroborate": (
        "Prefer a buy that two independent kinds of evidence support, such as "
        "fundamentals and open-market insider buying."
    ),
    "take-profit": (
        "Take profit when most of the expected gain has arrived, or when a large gain "
        "starts to fade and the reason to own the name is weaker. Let a strong name run."
    ),
    "exit-on-thesis": "Sell when the invalidation condition written at the time of purchase is met.",
    "diversify": "Keep no more than three holdings in one sector.",
}


class ChangeRejected(ValueError):
    """A proposed playbook change is outside what the manager may do."""


class Proposal(BaseModel):
    """One change to the playbook, as the weekly review writes it."""

    model_config = ConfigDict(extra="forbid")

    # "prompt", "setting:<name>", or a rule id.
    target: str
    # The full new text or the setting value. Null removes a rule.
    new_value: str | None
    reason: str
    evidence: str
    expected_effect: str
    review_after_days: int


def current(session: Session, now: datetime) -> PlaybookVersion:
    """The version in force. Writes version 1 on a fresh database."""
    row = session.scalar(select(PlaybookVersion).order_by(PlaybookVersion.version.desc()).limit(1))
    if row is not None:
        return row
    row = PlaybookVersion(
        version=1, prompt=SEED_PROMPT, rules=dict(SEED_RULES), settings=dict(SEED_SETTINGS), created_at=now
    )
    session.add(row)
    session.add(
        PlaybookChange(
            kind="seed", author="operator", from_version=None, to_version=1, target="playbook",
            reason="Starting playbook.", proposed_at=now, effective_at=now,
        )
    )
    session.flush()
    return row


def history(session: Session, limit: int = 50) -> list[PlaybookChange]:
    """Change log, newest first."""
    return list(
        session.scalars(select(PlaybookChange).order_by(PlaybookChange.id.desc()).limit(limit))
    )


def open_changes(session: Session) -> list[PlaybookChange]:
    """The changes that still wait for a verdict, oldest first."""
    return list(session.scalars(
        select(PlaybookChange)
        .where(PlaybookChange.kind == "change", PlaybookChange.verdict.is_(None))
        .order_by(PlaybookChange.id)
    ))


def changes_this_week(session: Session, now: datetime) -> int:
    local = now.replace(tzinfo=timezone.utc).astimezone(ET)
    monday = (local - timedelta(days=local.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    monday = monday.astimezone(timezone.utc).replace(tzinfo=None)
    return len(list(session.scalars(select(PlaybookChange.id).where(
        PlaybookChange.kind == "change", PlaybookChange.effective_at >= monday
    ))))


def apply_change(session: Session, proposal: Proposal, now: datetime) -> PlaybookChange:
    """Validate and apply one change. It is in force from the next decision run."""
    if changes_this_week(session, now) >= MAX_CHANGES_PER_WEEK:
        raise ChangeRejected(f"{MAX_CHANGES_PER_WEEK} changes were already made this week")
    proposal = proposal.model_copy(update={"target": proposal.target.strip()})
    if any(c.target == proposal.target for c in open_changes(session)):
        raise ChangeRejected("an earlier change to the same target still waits for its verdict")
    before = current(session, now)
    prompt, rules, settings = before.prompt, dict(before.rules), dict(before.settings)

    if proposal.target == "prompt":
        old, new = prompt, (proposal.new_value or "").strip()
        if not 200 <= len(new) <= MAX_PROMPT_CHARS:
            raise ChangeRejected(f"the prompt must have 200 to {MAX_PROMPT_CHARS} characters")
        prompt = new
    elif proposal.target.startswith("setting:"):
        name = proposal.target.removeprefix("setting:")
        if name not in SETTING_BOUNDS:
            raise ChangeRejected(f"unknown setting {name!r}")
        low, high = SETTING_BOUNDS[name]
        try:
            value = float(proposal.new_value or "")
        except ValueError:
            raise ChangeRejected(f"{name} needs a number, got {proposal.new_value!r}") from None
        if not low <= value <= high:
            raise ChangeRejected(f"{name}={value} is outside {low} to {high}")
        old, new = f"{settings[name]:g}", f"{value:g}"
        settings[name] = value
    else:
        rule_id = proposal.target
        if not rule_id or len(rule_id) > 40:
            raise ChangeRejected("a rule id must have 1 to 40 characters")
        old = rules.get(rule_id)
        new = (proposal.new_value or "").strip() or None
        if new is None:
            if old is None:
                raise ChangeRejected(f"no rule {rule_id!r} to remove")
            del rules[rule_id]
        else:
            if len(new) > MAX_RULE_CHARS:
                raise ChangeRejected(f"rule text is longer than {MAX_RULE_CHARS} characters")
            rules[rule_id] = new

    if old == new:
        raise ChangeRejected("the change does not change anything")
    _check_whole(rules, settings)

    after = PlaybookVersion(
        version=before.version + 1, prompt=prompt, rules=rules, settings=settings, created_at=now
    )
    row = PlaybookChange(
        kind="change", author="archie", from_version=before.version, to_version=after.version,
        target=proposal.target, old_value=old, new_value=new, reason=proposal.reason,
        evidence=proposal.evidence, expected_effect=proposal.expected_effect,
        proposed_at=now, effective_at=now,
        review_after=now + timedelta(days=min(56, max(14, proposal.review_after_days))),
    )
    session.add_all([after, row])
    session.flush()
    return row


def _check_whole(rules: dict, settings: dict) -> None:
    """Rules about the playbook as a whole, for a change and for its undo."""
    if not 1 <= len(rules) <= MAX_RULES:
        raise ChangeRejected(f"the playbook must have 1 to {MAX_RULES} rules")
    if not any(v for k, v in settings.items() if k.startswith("weight_")):
        raise ChangeRejected("at least one factor weight must be above zero")


def keep_change(session: Session, change: PlaybookChange, reason: str, now: datetime) -> None:
    """Close a change with the verdict 'kept'."""
    _close(change, "kept", reason, now)
    session.flush()


def undo_change(
    session: Session, change: PlaybookChange, *, author: str, reason: str, now: datetime
) -> PlaybookChange:
    """Undo one change under test and leave every other change in force."""
    if change.kind != "change" or change.verdict is not None:
        raise ChangeRejected(f"change {change.id} is not under test")
    before = current(session, now)
    prompt, rules, settings = before.prompt, dict(before.rules), dict(before.settings)
    if change.target == "prompt":
        prompt = change.old_value
    elif change.target.startswith("setting:"):
        settings[change.target.removeprefix("setting:")] = float(change.old_value)
    elif change.old_value is None:
        rules.pop(change.target, None)
    else:
        rules[change.target] = change.old_value
    _check_whole(rules, settings)
    _close(change, "rolled_back", reason, now)
    return _new_version(
        session, before, prompt, rules, settings, author=author, target=change.target,
        old=change.new_value, new=change.old_value, reason=reason, now=now,
    )


def rollback(session: Session, to_version: int, *, reason: str, now: datetime) -> PlaybookChange:
    """Operator command: put an earlier version back in force, as a new version."""
    target = session.get(PlaybookVersion, to_version)
    before = current(session, now)
    if target is None or to_version == before.version:
        raise ChangeRejected(f"cannot roll back to version {to_version}")
    for change in open_changes(session):
        if change.to_version > to_version:
            _close(change, "rolled_back", reason, now)
    return _new_version(
        session, before, target.prompt, dict(target.rules), dict(target.settings),
        author="operator", target="playbook", old=f"version {before.version}",
        new=f"content of version {to_version}", reason=reason, now=now,
    )


def _new_version(
    session: Session, before: PlaybookVersion, prompt: str, rules: dict, settings: dict, *,
    author: str, target: str, old: str | None, new: str | None, reason: str, now: datetime,
) -> PlaybookChange:
    """Write the version that a rollback produces, and its log entry."""
    after = PlaybookVersion(
        version=before.version + 1, prompt=prompt, rules=rules, settings=settings, created_at=now
    )
    row = PlaybookChange(
        kind="rollback", author=author, from_version=before.version, to_version=after.version,
        target=target, old_value=old, new_value=new, reason=reason,
        proposed_at=now, effective_at=now,
    )
    session.add_all([after, row])
    session.flush()
    return row


def _close(change: PlaybookChange, verdict: str, reason: str, now: datetime) -> None:
    change.verdict, change.verdict_reason, change.verdict_at = verdict, reason, now
