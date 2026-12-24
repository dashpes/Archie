"""Daily option summary per ticker, and the queries that read it.

The table keeps one compact row per ticker and trading day. It does not keep contracts.
None means "not known". Zero means a real zero.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint, delete, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from .models import Base

# IV rank needs about one quarter of history, so that the range includes an earnings period.
IV_RANK_MIN_DAYS = 60
IV_RANK_WINDOW_DAYS = 365
_MAX_AGE_DAYS = 5


class OptionsSummary(Base):
    """One ticker on one trading day, across the expirations that the collector selected."""

    __tablename__ = "options_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    # The trading day (US Eastern) of the volume and the volatility.
    # Open interest is the figure from the end of the day before.
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    # When the row became known (naive UTC). A backtest must filter on this column.
    collected_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    expirations: Mapped[int] = mapped_column(Integer, nullable=False)  # how many were read
    underlying_price: Mapped[float] = mapped_column(Float, nullable=False)

    call_volume: Mapped[int | None] = mapped_column(Integer, nullable=True)
    put_volume: Mapped[int | None] = mapped_column(Integer, nullable=True)
    call_open_interest: Mapped[int | None] = mapped_column(Integer, nullable=True)
    put_open_interest: Mapped[int | None] = mapped_column(Integer, nullable=True)
    put_call_volume_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    put_call_oi_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Annual volatility as a fraction: 0.35 is 35%.
    atm_iv_30d: Mapped[float | None] = mapped_column(Float, nullable=True)
    # IV of the 25-delta put minus the at-the-money IV, as a fraction.
    put_skew_25d: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Contracts with volume above open interest, and their share of the active contracts.
    unusual_contracts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    unusual_share: Mapped[float | None] = mapped_column(Float, nullable=True)

    # US dollars of dealer delta per 1% move. See estimate_gex for the assumption.
    gex_estimate_usd_per_1pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Share of the open interest that had a gamma value.
    gex_oi_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)

    __table_args__ = (UniqueConstraint("ticker", "as_of", name="uq_options_summary_ticker_day"),)


def replace_options_summaries(session: Session, rows: list[OptionsSummary]) -> None:
    """Store the rows. A row for the same ticker and day replaces the earlier one."""
    for row in rows:
        session.execute(
            delete(OptionsSummary).where(
                OptionsSummary.ticker == row.ticker, OptionsSummary.as_of == row.as_of
            )
        )
    session.add_all(rows)


def get_options_summary(
    session: Session, ticker: str, *, known_at: datetime | None = None
) -> OptionsSummary | None:
    """Newest row known at ``known_at`` (naive UTC, default now), or None if it is too old."""
    known_at = known_at or datetime.now(timezone.utc).replace(tzinfo=None)
    return session.scalar(
        select(OptionsSummary)
        .where(
            OptionsSummary.ticker == ticker,
            OptionsSummary.collected_at <= known_at,
            OptionsSummary.as_of >= known_at.date() - timedelta(days=_MAX_AGE_DAYS),
        )
        .order_by(OptionsSummary.as_of.desc())
        .limit(1)
    )


def get_iv_rank(
    session: Session, ticker: str, *, known_at: datetime | None = None
) -> float | None:
    """Position of the newest 30-day IV in its one-year range, from 0 to 100.

    Returns None if the newest row has no IV, if fewer than ``IV_RANK_MIN_DAYS`` days have
    an IV, or if the range is zero.
    """
    newest = get_options_summary(session, ticker, known_at=known_at)
    if newest is None or newest.atm_iv_30d is None:
        return None
    history = session.scalars(
        select(OptionsSummary.atm_iv_30d).where(
            OptionsSummary.ticker == ticker,
            OptionsSummary.as_of <= newest.as_of,
            OptionsSummary.as_of > newest.as_of - timedelta(days=IV_RANK_WINDOW_DAYS),
            OptionsSummary.atm_iv_30d.is_not(None),
        )
    ).all()
    low, high = min(history), max(history)
    if len(history) < IV_RANK_MIN_DAYS or high == low:
        return None
    return 100 * (newest.atm_iv_30d - low) / (high - low)
