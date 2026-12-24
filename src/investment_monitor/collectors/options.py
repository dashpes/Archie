"""Collector for a daily option summary per ticker, from the Public.com market data API.

The collector calls three read methods of the SDK client: ``get_quotes``,
``get_option_expirations`` and ``get_option_chain``. It must never call an order,
preflight or account method. The chain response includes the greeks, so there is no
separate greeks call.

Each ticker needs one call for the expirations and one call for each selected expiration
(five at most). One more call gets the prices of all the tickers. The documented limit is
10 requests each second for the account, and the trading calls share it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from statistics import mean, median
from typing import Any
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy.orm import Session

from ..config import Settings
from ..robo.market_hours import is_market_open, is_trading_day
from ..storage.options_models import OptionsSummary, replace_options_summaries
from .base import BaseCollector, CollectorError, CollectorResult

_ET = ZoneInfo("America/New_York")

CONTRACT_MULTIPLIER = 100
TARGET_DAYS = 30
# Without an expiration on each side of 30 days, one in this range is near enough.
_NEAR_TARGET_DAYS = range(15, 46)
# The at-the-money strike must be this near to the price.
_MAX_ATM_DISTANCE = 0.075
# A 25-delta put must have a delta in this range.
_PUT_DELTA_RANGE = (0.15, 0.35)
# An at-the-money IV above 5 is a percentage: 500% is not a realistic 30-day IV.
_MAX_IV_FRACTION = 5.0
# With fewer contracts traded, volume above open interest is only noise.
UNUSUAL_MIN_VOLUME = 100
# Each side (calls, puts) needs a gamma for this share of its open interest.
_MIN_GAMMA_COVERAGE = 0.5
_MIN_TICKER_SHARE = 0.5

# A digit after the root marks an adjusted contract (AAPL1), which does not deliver 100 shares.
_ADJUSTED_OSI = re.compile(r"^[A-Z.]+\d\s*\d{6}[CP]\d{8}")


@dataclass(frozen=True)
class Contract:
    """The facts used from one option quote. None means that the value is not known."""

    is_call: bool
    expiration: date
    strike: float | None
    volume: int | None
    open_interest: int | None
    iv: float | None
    delta: float | None
    gamma: float | None


def parse_contract(quote: Any, *, is_call: bool, expiration: date, today: date) -> Contract | None:
    """Read one SDK ``Quote``. Returns None for a failed quote or an adjusted contract."""
    if quote.outcome.value != "SUCCESS" or _ADJUSTED_OSI.match(quote.instrument.symbol):
        return None
    details = quote.option_details
    greeks = details.greeks if details else None
    # Without a bid and an ask, Public calculates the IV and greeks from the last trade,
    # which can be days old.
    if not (quote.bid and quote.ask and 0 < quote.bid <= quote.ask):
        greeks = None
    iv = _float(greeks.implied_volatility) if greeks else None
    return Contract(
        is_call=is_call,
        expiration=expiration,
        strike=_float(details.strike_price) if details else None,
        volume=_volume_today(quote, today),
        open_interest=quote.open_interest,
        iv=iv if iv and iv > 0 else None,
        delta=_float(greeks.delta) if greeks else None,
        gamma=_float(greeks.gamma) if greeks else None,
    )


def _volume_today(quote: Any, today: date) -> int | None:
    """The API gives the volume of the day of the LAST trade, which can be an earlier day."""
    if quote.last_timestamp is None:
        return 0 if quote.volume == 0 else None
    return quote.volume if _et_date(quote.last_timestamp) == today else 0


def _et_date(moment: datetime) -> date:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(_ET).date()


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def select_expirations(expirations: list[date], today: date) -> list[date]:
    """Select five expirations at most, in date order.

    The two nearest show the short-term trading. The two around 30 days give the IV. The
    next monthly expiration usually has the most open interest. An expiration today is
    not used, because it is gone before the next decision.
    """
    future = sorted({e for e in expirations if e > today})
    before = [e for e in future if (e - today).days <= TARGET_DAYS]
    after = [e for e in future if (e - today).days > TARGET_DAYS]
    monthly = [e for e in future if _is_monthly(e)]
    return sorted({*future[:2], *before[-1:], *after[:1], *monthly[:1]})


def _is_monthly(day: date) -> bool:
    """The third Friday, or the Thursday before it when that Friday is a holiday."""
    if day.weekday() == 4:
        return 15 <= day.day <= 21
    return (
        day.weekday() == 3
        and 14 <= day.day <= 20
        and not is_trading_day(day.replace(day=day.day + 1))
    )


def summarize(contracts: list[Contract], price: float, today: date) -> dict[str, Any]:
    """Calculate the stored figures for one ticker (pure)."""
    calls = [c for c in contracts if c.is_call]
    puts = [c for c in contracts if not c.is_call]
    call_volume, put_volume = _total(calls, "volume"), _total(puts, "volume")
    call_oi, put_oi = _total(calls, "open_interest"), _total(puts, "open_interest")

    active = [
        c for c in contracts
        if c.volume is not None and c.open_interest is not None and c.volume >= UNUSUAL_MIN_VOLUME
    ]
    unusual = [c for c in active if c.volume > c.open_interest]
    comparable = any(c.volume is not None and c.open_interest is not None for c in contracts)

    atm_iv, skew = _volatility(contracts, price, today)
    gex, coverage = estimate_gex(contracts, price)
    return {
        "call_volume": call_volume,
        "put_volume": put_volume,
        "call_open_interest": call_oi,
        "put_open_interest": put_oi,
        "put_call_volume_ratio": _ratio(put_volume, call_volume),
        "put_call_oi_ratio": _ratio(put_oi, call_oi),
        "atm_iv_30d": atm_iv,
        "put_skew_25d": skew,
        "unusual_contracts": len(unusual) if comparable else None,
        "unusual_share": _ratio(len(unusual), len(active)),
        "gex_estimate_usd_per_1pct": gex,
        "gex_oi_coverage": coverage,
    }


def _total(contracts: list[Contract], field: str) -> int | None:
    """Sum of the known values. None if no value is known."""
    known = [v for c in contracts if (v := getattr(c, field)) is not None]
    return sum(known) if known else None


def _ratio(top: int | None, bottom: int | None) -> float | None:
    return None if top is None or not bottom else top / bottom


def _volatility(
    contracts: list[Contract], price: float, today: date
) -> tuple[float | None, float | None]:
    """The 30-day at-the-money IV and the 25-delta put skew, both as fractions."""
    by_days: dict[int, list[Contract]] = {}
    for c in contracts:
        if c.iv is not None and c.strike is not None:
            by_days.setdefault((c.expiration - today).days, []).append(c)
    atm = {d: iv for d, group in by_days.items() if (iv := _atm_iv(group, price)) is not None}
    if not atm:
        return None, None
    # The API documents no unit for IV. The at-the-money level shows which one it is.
    scale = 0.01 if median(atm.values()) > _MAX_IV_FRACTION else 1.0
    atm = {d: iv * scale for d, iv in atm.items()}

    nearest = min(atm, key=lambda d: abs(d - TARGET_DAYS))
    skew = None
    if nearest in _NEAR_TARGET_DAYS:
        low, high = _PUT_DELTA_RANGE
        wing = [
            c for c in by_days[nearest]
            if not c.is_call and c.delta is not None and low <= abs(c.delta) <= high
        ]
        if wing:
            put = min(wing, key=lambda c: abs(abs(c.delta) - 0.25))
            skew = put.iv * scale - atm[nearest]
    return _iv_at_target(atm), skew


def _atm_iv(contracts: list[Contract], price: float) -> float | None:
    """Mean of the call IV and the put IV at the strike nearest to the price."""
    strike = min((c.strike for c in contracts), key=lambda s: abs(s - price))
    if abs(strike - price) > _MAX_ATM_DISTANCE * price:
        return None
    return mean(c.iv for c in contracts if c.strike == strike)


def _iv_at_target(atm: dict[int, float]) -> float | None:
    """Interpolate to 30 days. Total variance (IV squared x time) is linear in time."""
    before = max((d for d in atm if d <= TARGET_DAYS), default=None)
    after = min((d for d in atm if d > TARGET_DAYS), default=None)
    if before is None or after is None:
        only = after if before is None else before
        return atm[only] if only in _NEAR_TARGET_DAYS else None
    weight = (TARGET_DAYS - before) / (after - before)
    variance = (1 - weight) * atm[before] ** 2 * before + weight * atm[after] ** 2 * after
    return (variance / TARGET_DAYS) ** 0.5


def estimate_gex(contracts: list[Contract], price: float) -> tuple[float | None, float | None]:
    """Estimate the dealer gamma exposure, and give the share of open interest it covers.

    Assumption: dealers are LONG all calls and SHORT all puts. The real dealer position is
    not public, and for a single stock the assumption is frequently wrong. Use the sign and
    the relative size only.

    Formula: sum of sign x gamma x open interest x 100 x price^2 x 0.01, where the sign is
    +1 for a call and -1 for a put.

    Unit: US dollars of delta that dealers must trade for a 1% move of the stock. A positive
    value means that they trade against the move. It covers the selected expirations only.

    The estimate is None if calls or puts have a gamma for less than half of their open
    interest, because the missing side would set the sign.
    """
    total = covered = known = 0.0
    enough = True
    for is_call, sign in ((True, 1), (False, -1)):
        side = [c for c in contracts if c.is_call is is_call and c.open_interest is not None]
        side_oi = sum(c.open_interest for c in side)
        with_gamma = [c for c in side if c.gamma is not None]
        side_covered = sum(c.open_interest for c in with_gamma)
        total += sign * sum(c.gamma * c.open_interest for c in with_gamma)
        known += side_oi
        covered += side_covered
        if not side or side_covered < _MIN_GAMMA_COVERAGE * side_oi:
            enough = False
    if not known:
        return None, None
    estimate = total * CONTRACT_MULTIPLIER * price**2 * 0.01
    return (estimate if enough else None), covered / known


class OptionsCollector(BaseCollector):
    """Store one option summary per ticker for the current trading day.

    ``client`` is the SDK client (``PublicBroker(...).client``) with a default account number.
    """

    name = "options"
    # Below the limit of 10 each second, so that the trading calls always have room.
    rate_limit_calls = 4
    rate_limit_period = 1

    def __init__(self, session: Session, config: Settings, client: Any):
        super().__init__(session, config)
        self.client = client

    async def collect(self, tickers: list[str]) -> CollectorResult:
        return await self.collect_all(tickers)

    async def collect_single(self, ticker: str) -> int:
        return (await self.collect_all([ticker])).records_collected

    async def collect_all(
        self, tickers: list[str], *, now: datetime | None = None
    ) -> CollectorResult:
        """Collect all the tickers. Does nothing when the market is closed.

        Quotes from outside the regular session are stale, thus they are not stored.
        """
        started_at = datetime.now()
        now = (now or datetime.now(_ET)).astimezone(_ET)
        tickers = sorted({t.upper() for t in tickers})
        rows: list[OptionsSummary] = []
        errors: list[str] = []

        def result(success: bool) -> CollectorResult:
            return CollectorResult(
                collector_name=self.name, success=success, records_collected=len(rows),
                errors=errors, started_at=started_at, finished_at=datetime.now(),
            )

        if not tickers or not is_market_open(now):
            logger.info(f"{self.name}: no tickers or the market is closed; nothing to do")
            return result(True)

        try:
            prices = await self._prices(tickers, now.date())
        except Exception as e:  # noqa: BLE001 - no prices means that no ticker can work
            errors.append(f"quotes failed: {_describe(e)}")
            return result(False)

        for ticker in tickers:
            try:
                if ticker not in prices:
                    raise CollectorError("no price from today")
                rows.append(await self._summary(ticker, prices[ticker], now))
            except Exception as e:  # noqa: BLE001 - one bad ticker must not stop the run
                errors.append(f"{ticker}: {_describe(e)}")
        for error in errors:
            logger.warning(f"{self.name}: {error}")

        success = len(rows) >= _MIN_TICKER_SHARE * len(tickers)
        # A figure that is absent for every ticker is a changed format, not a thin market.
        for field in ("call_volume", "call_open_interest", "atm_iv_30d"):
            if rows and not any(getattr(r, field) for r in rows):
                errors.append(f"no ticker has {field}")
                success = False
        replace_options_summaries(self.session, rows)
        self.session.commit()
        return result(success)

    async def contracts(self, ticker: str, today: date) -> list[Contract]:
        """Read the selected chains of one ticker. One failed chain fails the ticker,
        because totals from fewer expirations do not compare with other days."""
        from public_api_sdk import OptionChainRequest, OptionExpirationsRequest

        instrument = _equity(ticker)
        listed = await self._call(
            self.client.get_option_expirations, OptionExpirationsRequest(instrument=instrument)
        )
        found: list[Contract] = []
        for expiration in select_expirations(
            [date.fromisoformat(e) for e in listed.expirations], today
        ):
            chain = await self._call(
                self.client.get_option_chain,
                OptionChainRequest(instrument=instrument, expiration_date=expiration.isoformat()),
            )
            for quotes, is_call in ((chain.calls, True), (chain.puts, False)):
                parsed = (
                    parse_contract(q, is_call=is_call, expiration=expiration, today=today)
                    for q in quotes
                )
                found.extend(c for c in parsed if c is not None)
        if not found:
            raise CollectorError("no option contracts")
        return found

    async def _summary(self, ticker: str, price: float, now: datetime) -> OptionsSummary:
        contracts = await self.contracts(ticker, now.date())
        return OptionsSummary(
            ticker=ticker,
            as_of=now.date(),
            collected_at=now.astimezone(timezone.utc).replace(tzinfo=None),
            expirations=len({c.expiration for c in contracts}),
            underlying_price=price,
            **summarize(contracts, price, now.date()),
        )

    async def _prices(self, tickers: list[str], today: date) -> dict[str, float]:
        """Last price of each ticker that traded today."""
        by_symbol = {_equity(t).symbol: t for t in tickers}
        quotes = await self._call(self.client.get_quotes, [_equity(t) for t in tickers])
        return {
            by_symbol[q.instrument.symbol]: float(q.last)
            for q in quotes
            if q.instrument.symbol in by_symbol
            and q.last
            and q.last_timestamp
            and _et_date(q.last_timestamp) == today
        }

    async def _call(self, method: Callable[[Any], Any], request: Any) -> Any:
        """One rate-limited SDK call. The SDK already retries a 429 and a 5xx response."""
        await self._rate_limit()
        return method(request)


def _equity(ticker: str) -> Any:
    """The SDK instrument. The database has BRK-B where Public has BRK.B."""
    from public_api_sdk import InstrumentType, OrderInstrument

    return OrderInstrument(symbol=ticker.replace("-", "."), type=InstrumentType.EQUITY)


def _describe(error: Exception) -> str:
    """Name an error without its text: a connection error contains the account number."""
    if isinstance(error, CollectorError):
        return str(error)
    status = getattr(error, "status_code", None)
    return f"{type(error).__name__} {status}" if status else type(error).__name__
