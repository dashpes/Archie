"""Queries for institutional holdings from SEC Form 13F."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from .institutional_models import InstitutionalHolding, InstitutionalQuarter


def latest_institutional_quarter(session: Session) -> InstitutionalQuarter | None:
    """The newest complete quarter. Show its dates with the data, which can be almost 6 months old."""
    return session.scalar(
        select(InstitutionalQuarter).order_by(InstitutionalQuarter.period_end.desc()).limit(1))


def get_latest_institutional_holdings(session: Session) -> dict[str, InstitutionalHolding]:
    """The rows of the newest complete quarter, by ticker."""
    quarter = latest_institutional_quarter(session)
    if quarter is None:
        return {}
    rows = session.scalars(select(InstitutionalHolding).where(
        InstitutionalHolding.period_end == quarter.period_end))
    return {row.ticker: row for row in rows}
