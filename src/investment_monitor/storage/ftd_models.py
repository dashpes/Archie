"""SQLAlchemy ORM model and queries for SEC fails-to-deliver data.

Brand-new table (never an ``ALTER``) so ``Base.metadata.create_all`` creates it on the
live DB with no migration.
"""

from datetime import date, timedelta

from sqlalchemy import Date, Float, Integer, String, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Mapped, Session, mapped_column

from .models import Base


class FailToDeliver(Base):
    """The outstanding fails-to-deliver balance of one ticker on one settlement date.

    WARNING: Do not add the quantities of different days. ``quantity`` is the TOTAL
    balance that is outstanding on that day. It is not the number of new fails. The same
    failed share is in the balance of each day until it settles, so a sum counts it many
    times. Compare the days, or use the maximum or the latest value.

    No row for a day means that the SEC reported no balance. That is zero fails, or a
    symbol that the file does not contain. A fail is not evidence of a short sale: long
    sales also fail.
    """

    __tablename__ = "fails_to_deliver"

    # App format: BRK-B, not the BRKB of the SEC file.
    ticker: Mapped[str] = mapped_column(String(10), primary_key=True)
    settlement_date: Mapped[date] = mapped_column(Date, primary_key=True)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    # The closing price of the PREVIOUS day. NULL when the SEC gives no price.
    price: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The US Eastern date on which the file became public, usually 2 to 4 weeks after settlement.
    public_date: Mapped[date] = mapped_column(Date, nullable=False)

    # The primary key is the only index, so the table needs no separate rowid.
    __table_args__ = {"sqlite_with_rowid": False}


def insert_fails(session: Session, rows: list[dict]) -> int:
    """Insert the rows that are not in the table. Return the number of new rows.

    An existing row keeps its first value, because that value is what a reader could
    know at ``public_date``.
    """
    if not rows:
        return 0
    stmt = insert(FailToDeliver.__table__).on_conflict_do_nothing()
    return session.connection().execute(stmt, rows).rowcount


def get_fails_to_deliver(
    session: Session, ticker: str, *, as_of: date, days: int = 90
) -> list[FailToDeliver]:
    """Daily balances of a ticker that were public before ``as_of``, oldest first.

    ``days`` is the length of the settlement-date window. A file that became public on
    ``as_of`` is not included, because the SEC can publish it after the market opens.
    Do not add the quantities: see :class:`FailToDeliver`.
    """
    stmt = (
        select(FailToDeliver)
        .where(
            FailToDeliver.ticker == ticker,
            FailToDeliver.settlement_date >= as_of - timedelta(days=days),
            FailToDeliver.public_date < as_of,
        )
        .order_by(FailToDeliver.settlement_date)
    )
    return list(session.scalars(stmt))
