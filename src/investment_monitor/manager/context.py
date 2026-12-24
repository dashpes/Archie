"""Everything the manager is shown before it decides, built from stored data."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from investment_monitor.manager.ledger import Holding, Ledger, et_date
from investment_monitor.manager.market import Splits, close_today_units
from investment_monitor.manager.policy import PARKING, parked_value
from investment_monitor.robo.models import AccountState
from investment_monitor.storage import (
    ConfluenceFinding,
    ManagerDecision,
    MaterialEvent,
    NewsItem,
    Price,
    RoboRun,
    TickerScore,
    get_universe_tickers,
    latest_score,
    latest_snapshot,
)

FACTORS = ("value", "growth", "quality", "momentum", "sentiment")
_SCORE_MAX_AGE_DAYS = 5
_HEADLINES = 5
# Stored figures that the scores are made from, so that a sell condition can name one.
_FUNDAMENTALS = (
    "pe_ratio", "ps_ratio", "revenue_growth_yoy", "eps_growth_yoy", "roe", "profit_margin",
    "debt_to_equity", "dividend_yield", "payout_ratio", "free_cash_flow", "market_cap",
)


def pick_candidates(
    session: Session, engine: dict[str, float], *, exclude: set[str], today: date
) -> list[str]:
    """Best index members by the playbook's own weighting of the five factor scores."""
    universe = set(get_universe_tickers(session)) - exclude
    rows = session.scalars(
        select(TickerScore)
        .where(TickerScore.as_of >= today - timedelta(days=_SCORE_MAX_AGE_DAYS))
        .order_by(TickerScore.as_of, TickerScore.scorer_version)
    )
    newest = {r.ticker: r for r in rows if r.ticker in universe}
    scored = [(weighted_score(r, engine), t) for t, r in newest.items()]
    ranked = sorted((-s, t) for s, t in scored if s is not None and s >= engine["min_score"])
    return [t for _score, t in ranked][: int(engine["candidate_count"])]


def weighted_score(row: TickerScore, engine: dict[str, float]) -> float | None:
    """Weighted mean of the factors present. None where the scorer gave no composite,
    which means that too few factors had data."""
    if row.composite is None:
        return None
    parts = [(engine[f"weight_{f}"], getattr(row, f)) for f in FACTORS]
    parts = [(w, v) for w, v in parts if v is not None and w > 0]
    total = sum(w for w, _v in parts)
    return sum(w * v for w, v in parts) / total if total else None


def describe(session: Session, ticker: str, today: date, splits: Splits) -> dict:
    """Facts about one name: scores, fundamentals, returns, news, filings, insider clusters."""
    since = datetime.combine(today - timedelta(days=14), datetime.min.time())
    score = latest_score(session, ticker)
    snapshot = latest_snapshot(session, ticker)
    figures = (snapshot.data or {}) if snapshot else {}
    news = session.scalars(
        select(NewsItem)
        .where(NewsItem.ticker == ticker, NewsItem.published_at >= since)
        .order_by(NewsItem.published_at.desc())
        .limit(_HEADLINES)
    )
    events = session.scalars(
        select(MaterialEvent)
        .where(MaterialEvent.ticker == ticker, MaterialEvent.filed_date >= since.date())
        .order_by(MaterialEvent.filed_date.desc())
        .limit(5)
    )
    findings = session.scalars(
        select(ConfluenceFinding)
        .where(ConfluenceFinding.ticker == ticker, ConfluenceFinding.as_of_date >= since.date())
        .order_by(ConfluenceFinding.as_of_date.desc())
        .limit(2)
    )
    return {
        "ticker": ticker,
        "sector": figures.get("sector"),
        "scores_0_to_100": {f: _round(getattr(score, f)) for f in FACTORS} if score else None,
        "score_date": str(score.as_of) if score else None,
        "fundamentals": {
            f: float(f"{figures[f]:.4g}") for f in _FUNDAMENTALS if figures.get(f) is not None
        },
        "fundamentals_date": str(snapshot.as_of) if snapshot else None,
        "return_pct": _returns(session, ticker, today, splits),
        "headlines": [
            {"date": str(n.published_at.date()), "label": n.sentiment, "text": n.headline[:200]}
            for n in news
        ],
        "filings_8k": [
            {"date": str(e.filed_date), "items": e.items, "text": (e.item_descriptions or "")[:200]}
            for e in events
        ],
        "insider_and_congress": [f.narrative[:300] for f in findings],
    }


def build(
    session: Session, account: AccountState, ledger: Ledger, candidates: list[str], today: date,
    splits: Splits, indicators: dict[str, dict],
) -> dict:
    """The full briefing for one decision run."""
    return {
        "date": str(today),
        "account": {
            "total_value": _round(account.total_value, 2),
            "cash": _round(account.settled_cash, 2),
            "parked_cash": _round(parked_value(account), 2),
            "parked_cash_pct": _round(parked_value(account) / account.total_value * 100),
        },
        "market_indicators": indicators,
        "holdings": [
            {
                **describe(session, p.symbol, today, splits),
                "weight_pct": _round(p.market_value / account.total_value * 100),
                "price": _round(p.price, 2),
                **_position(session, p.symbol, p.price, p.unrealized_return,
                            ledger.holdings.get(p.symbol), today, splits),
            }
            for p in account.positions if p.symbol != PARKING
        ],
        "candidates": [describe(session, t, today, splits) for t in candidates],
        "recent_market_views": _recent_views(session),
    }


def _position(
    session: Session, ticker: str, price: Decimal, gain: Decimal | None,
    holding: Holding | None, today: date, splits: Splits,
) -> dict:
    """How the position has done since purchase, and why it was bought."""
    if holding is None:
        return {"bought_by_you": False}
    bought = et_date(holding.opened_at)
    rows = session.scalars(select(Price).where(Price.ticker == ticker, Price.date >= bought))
    closes = [close_today_units(r, splits) for r in rows]
    top = max([price, *(Decimal(str(c)) for c in closes)])
    entry = session.scalar(
        select(ManagerDecision)
        .where(ManagerDecision.ticker == ticker, ManagerDecision.action == "buy",
               ManagerDecision.outcome == "executed")
        .order_by(ManagerDecision.id.desc()).limit(1)
    )
    return {
        "bought_by_you": True,
        "days_held": (today - bought).days,
        "gain_pct": _round(gain * 100) if gain is not None else None,
        "below_high_since_purchase_pct": _round((1 - price / top) * 100),
        "why_you_bought": holding.reason,
        "invalidation": entry.invalidation if entry else "",
    }


def _returns(session: Session, ticker: str, today: date, splits: Splits) -> dict:
    """Price returns, without dividends."""
    rows = list(session.scalars(
        select(Price)
        .where(Price.ticker == ticker, Price.date >= today - timedelta(days=380))
        .order_by(Price.date.desc())
    ))
    if not rows:
        return {}
    series = [close_today_units(r, splits) for r in rows]
    return {
        name: _round((series[0] / series[n] - 1) * 100)
        for name, n in (("1_month", 21), ("3_months", 63), ("12_months", 250))
        if len(series) > n and series[n]
    }


def _recent_views(session: Session) -> list[dict]:
    rows = session.scalars(
        select(RoboRun).where(RoboRun.source == "manager", RoboRun.status == "completed")
        .order_by(RoboRun.started_at.desc()).limit(5)
    )
    return [{"date": str(et_date(r.started_at)), "view": r.notes} for r in rows if r.notes]


def _round(value, digits: int = 1):
    return None if value is None else round(float(value), digits)
