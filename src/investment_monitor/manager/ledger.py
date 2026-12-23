"""What the bot itself bought and sold, replayed from its own order rows.

The order table is the only record. The paper account, entry dates and cooldowns are
all derived from it, so there is no second copy of the state that can drift.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from investment_monitor.manager.market import ET, Dividends, Splits, split_factor
from investment_monitor.robo.broker import PlacedOrder, PreflightResult
from investment_monitor.robo.models import AccountState, OrderSide, Position, ProposedOrder
from investment_monitor.storage import RoboOrder

_DUST = Decimal("0.000001")
# Paper fills are this much worse than the quote, on both sides.
PAPER_SLIPPAGE = Decimal("0.0005")


@dataclass
class Holding:
    quantity: Decimal
    unit_cost: Decimal
    opened_at: datetime
    reason: str


@dataclass
class Ledger:
    cash_flow: Decimal = Decimal("0")
    holdings: dict[str, Holding] = field(default_factory=dict)
    last_sold: dict[str, datetime] = field(default_factory=dict)
    # Live buys whose result the broker has not confirmed yet.
    pending_buys: set[str] = field(default_factory=set)


def executed_orders(session: Session, *, paper: bool) -> list[RoboOrder]:
    """Orders that reached the account, oldest first. An unfilled live order counts until
    the broker reports that it ended with no fill."""
    stmt = select(RoboOrder).order_by(RoboOrder.created_at, RoboOrder.id)
    if paper:
        stmt = stmt.where(RoboOrder.simulated.is_(True))
    else:
        stmt = stmt.where(
            RoboOrder.placed.is_(True),
            RoboOrder.simulated.is_(False),
            or_(RoboOrder.fill_status.is_(None), RoboOrder.fill_quantity > 0),
        )
    return list(session.scalars(stmt))


def et_date(moment: datetime):
    """US Eastern date of a naive-UTC timestamp."""
    return moment.replace(tzinfo=timezone.utc).astimezone(ET).date()


def replay(orders: list[RoboOrder], splits: Splits | None = None) -> Ledger:
    """Fold orders into cash flow and holdings. Shares are in today's units after splits."""
    ledger = Ledger()
    for o in orders:
        if o.side == OrderSide.SELL.value:
            # The manager sells whole positions, but a live sell can fill in part.
            sold = _dec(o.fill_quantity) if o.fill_quantity else None
            if o.fill_price is not None and sold:
                ledger.cash_flow += _dec(o.fill_price) * sold
            ledger.last_sold[o.symbol] = o.created_at
            ledger.pending_buys.discard(o.symbol)
            holding = ledger.holdings.get(o.symbol)
            if holding is not None:
                holding.quantity -= sold if sold is not None else holding.quantity
                if holding.quantity <= _DUST:
                    del ledger.holdings[o.symbol]
            continue
        price, quantity = _dec(o.fill_price or 0), _dec(o.fill_quantity or 0)
        ledger.cash_flow -= price * quantity
        factor = split_factor(splits or {}, o.symbol, et_date(o.created_at))
        if o.fill_status is None and not o.simulated:
            ledger.pending_buys.add(o.symbol)
        cost, shares, opened = price * quantity, quantity * factor, o.created_at
        earlier = ledger.holdings.get(o.symbol)
        if earlier is not None:
            cost += earlier.unit_cost * earlier.quantity
            shares += earlier.quantity
            opened = earlier.opened_at
        ledger.holdings[o.symbol] = Holding(
            quantity=shares, unit_cost=cost / shares if shares else Decimal("0"),
            opened_at=opened, reason=o.rationale or "",
        )
    return ledger


def dividends_received(orders: list[RoboOrder], splits: Splits, dividends: Dividends) -> Decimal:
    """Cash from dividends, for the shares held at the close before each ex-date."""
    total = Decimal("0")
    for o in orders:
        bought = et_date(o.created_at)
        shares = _dec(o.fill_quantity or 0) * split_factor(splits, o.symbol, bought)
        sign = -1 if o.side == OrderSide.SELL.value else 1
        total += sum(
            (sign * shares * amount for day, amount in dividends.get(o.symbol, []) if day > bought),
            Decimal("0"),
        )
    return total


class PaperBroker:
    """A cash account that exists only in the order table. Never contacts Public.com."""

    dry_run = True

    def __init__(self, ledger: Ledger, starting_cash: float, prices: dict[str, Decimal]) -> None:
        self._ledger = ledger
        self._cash = Decimal(str(starting_cash)) + ledger.cash_flow
        self._prices = prices

    def get_account_state(self) -> AccountState:
        positions = [
            Position(
                symbol=symbol, quantity=h.quantity, unit_cost=h.unit_cost,
                price=self._prices.get(symbol, Decimal("0")),
            )
            for symbol, h in sorted(self._ledger.holdings.items())
            if h.quantity > _DUST
        ]
        return AccountState(
            account_id="paper", account_type="PAPER", is_cash_account=True, has_margin=False,
            settled_cash=self._cash, positions=positions,
        )

    def get_quotes(self, symbols: list[str]) -> dict[str, Decimal]:
        return {s: self._prices[s] for s in symbols if s in self._prices}

    def preflight(self, order: ProposedOrder) -> PreflightResult:
        return PreflightResult(ok=True, message="paper")

    def place_order(self, order: ProposedOrder, order_id: str | None = None) -> PlacedOrder:
        quote = self._prices[order.symbol]
        if order.side is OrderSide.BUY:
            price = quote * (1 + PAPER_SLIPPAGE)
            quantity = (order.notional or Decimal("0")) / price
        else:
            price = quote * (1 - PAPER_SLIPPAGE)
            quantity = order.quantity or Decimal("0")
        return PlacedOrder(
            order_id=order_id or f"paper-{uuid.uuid4()}", status="FILLED", simulated=True,
            raw={"price": price, "quantity": quantity},
        )


def _dec(value: float) -> Decimal:
    return Decimal(str(value))
