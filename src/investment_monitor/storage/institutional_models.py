"""SQLAlchemy ORM models for institutional holdings from SEC Form 13F.

The tables hold totals for each ticker and quarter, not the holdings of each manager. One quarter
has about 4 million source rows and about 500 stored rows.
"""

from datetime import date, datetime

from sqlalchemy import BigInteger, Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from .models import Base


class InstitutionalQuarter(Base):
    """One complete 13F quarter. A quarter without a row here is not available yet."""

    __tablename__ = "institutional_quarters"

    period_end: Mapped[date] = mapped_column(Date, primary_key=True)
    # The day the SEC posted the data set. A backtest must not use the quarter before this day.
    published_date: Mapped[date] = mapped_column(Date, nullable=False)
    # Managers that filed a holdings report for the quarter.
    managers: Mapped[int] = mapped_column(Integer, nullable=False)
    source_url: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )


class InstitutionalHolding(Base):
    """The 13F totals of one ticker at the end of one quarter."""

    __tablename__ = "institutional_holdings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    period_end: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    # Managers that hold shares. A manager that holds only options does not count.
    holders: Mapped[int] = mapped_column(Integer, nullable=False)
    # As reported on the quarter end, without an adjustment for splits. Do not subtract the totals
    # of two quarters: the set of managers is not the same. Use the change columns.
    shares: Mapped[int] = mapped_column(BigInteger, nullable=False)
    value_usd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # Value of the shares below the options, not the option premium. Not part of value_usd.
    call_value_usd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    put_value_usd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # Change from the previous quarter, for the managers that reported in both quarters. NULL if a
    # split, a merger, or a new listing makes the two share counts not comparable.
    holders_change: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shares_change_pct: Mapped[float | None] = mapped_column(Float, nullable=True)

    __table_args__ = (
        UniqueConstraint("ticker", "period_end", name="uq_institutional_holding"),
    )
