"""Storage for FINRA consolidated short INTEREST: open short positions, two times a month.

This is not daily short sale VOLUME. Short interest counts the positions that are open on
a settlement date. Short sale volume counts the trades of one day.

FINRA writes symbols without a separator: BRK.B is "BRKB". The table keeps the FINRA
symbol. ``get_short_interest`` accepts the app format ("BRK-B"), "BRK.B" and "BRK/B".
"""

from __future__ import annotations

import re
from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String, select
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.sql import func

from .models import Base


class ShortInterest(Base):
    """The short interest of one symbol on one settlement date, as first collected.

    ``publication_date`` is DERIVED from the FINRA schedule rule, because the source does
    not give it. The data becomes public at or before 16:40 US Eastern on that date.
    """

    __tablename__ = "short_interest"

    symbol: Mapped[str] = mapped_column(String(14), primary_key=True)
    settlement_date: Mapped[date] = mapped_column(Date, primary_key=True, index=True)
    publication_date: Mapped[date] = mapped_column(Date, nullable=False)
    shares_short: Mapped[int] = mapped_column(Integer, nullable=False)
    # Not adjusted for a split. Includes a FINRA revision of the earlier period.
    previous_shares_short: Mapped[int] = mapped_column(Integer, nullable=False)
    avg_daily_volume: Mapped[int] = mapped_column(Integer, nullable=False)
    # FINRA shows 1.0 for each value of 1 or less. None replaces the 999.99 placeholder.
    days_to_cover: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The FINRA market code, for example NYSE, NNM (Nasdaq Global) or OTC.
    market_class: Mapped[str | None] = mapped_column(String(10), nullable=True)
    split_in_period: Mapped[bool] = mapped_column(Boolean, nullable=False)
    previous_revised: Mapped[bool] = mapped_column(Boolean, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    @property
    def change_pct(self) -> float | None:
        """Percent change from the previous period. None after a split or from zero."""
        if self.split_in_period or not self.previous_shares_short:
            return None
        return 100 * (self.shares_short / self.previous_shares_short - 1)


def stored_settlement_dates(session: Session) -> set[date]:
    """The settlement dates that the table already contains."""
    return set(session.scalars(select(ShortInterest.settlement_date).distinct()))


def get_short_interest(
    session: Session, ticker: str, *, as_of: date, periods: int = 2
) -> list[ShortInterest]:
    """The newest periods that were public before the day ``as_of``, newest first.

    A period that FINRA publishes on ``as_of`` is excluded, because FINRA can publish
    after the market close.
    """
    stmt = (
        select(ShortInterest)
        .where(
            ShortInterest.symbol == re.sub(r"[-./]", "", ticker.upper()),
            ShortInterest.publication_date < as_of,
        )
        .order_by(ShortInterest.settlement_date.desc())
        .limit(periods)
    )
    return list(session.scalars(stmt))
