"""Storage for the FINRA daily short sale volume, and the ratio query.

CAUTION: Do not read these numbers as short interest or as full market volume.

- They cover off-exchange trades that are reported to FINRA facilities only. Trades on
  the exchanges are not included, so ``total_volume`` is less than the market volume.
- They count short SALES during one day, not open short positions. They include the
  hedges of market makers, so a ratio of 40% to 50% is normal. Only a departure from
  the average of the same name has meaning.
"""

from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, String, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from .models import Base

AVERAGE_DAYS = 20


class ShortVolume(Base):
    """The off-exchange short sale volume of one ticker on one trade date.

    The values are the sum of all FINRA facilities, as first collected.
    """

    __tablename__ = "short_volume"

    ticker: Mapped[str] = mapped_column(String(20), primary_key=True)
    trade_date: Mapped[date] = mapped_column(Date, primary_key=True)
    # Volumes are floats because FINRA includes fractional shares.
    short_volume: Mapped[float] = mapped_column(Float, nullable=False)
    short_exempt_volume: Mapped[float] = mapped_column(Float, nullable=False)
    total_volume: Mapped[float] = mapped_column(Float, nullable=False)
    # DERIVED, because the source does not give it: midnight US Eastern at the end of the
    # trade date, in naive UTC. A backtest must compare this time, not the trade date,
    # with its decision time.
    published_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    # The primary key is the only access path, so a separate rowid is wasted space.
    __table_args__ = {"sqlite_with_rowid": False}


@dataclass(frozen=True)
class ShortVolumeRatio:
    """The latest short sale ratio of a ticker, and its normal level."""

    trade_date: date
    ratio: float
    # Mean ratio of the 20 stored days before ``trade_date``. None if there are fewer.
    average: float | None


def stored_trade_dates(session: Session) -> set[date]:
    """The trade dates that the table already contains."""
    return set(session.scalars(select(ShortVolume.trade_date).distinct()))


def get_short_volume_ratio(session: Session, ticker: str) -> ShortVolumeRatio | None:
    """Return the latest ratio of a ticker and its 20-day average, or None without data.

    The average does not include the latest day, so that a spike does not hide itself.
    """
    stmt = (
        select(ShortVolume.trade_date, ShortVolume.short_volume / ShortVolume.total_volume)
        .where(ShortVolume.ticker == ticker, ShortVolume.total_volume > 0)
        .order_by(ShortVolume.trade_date.desc())
        .limit(AVERAGE_DAYS + 1)
    )
    days = session.execute(stmt).all()
    if not days:
        return None
    (trade_date, ratio), *earlier = days
    average = None
    if len(earlier) == AVERAGE_DAYS:
        average = sum(r for _, r in earlier) / AVERAGE_DAYS
    return ShortVolumeRatio(trade_date, ratio, average)
