"""The limits on the manager's decisions. Pure functions; no I/O and no model.

These run before the guardrail gate. The gate protects the account (cash only, long
only, order size). This module protects the strategy from churn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal

from investment_monitor.manager.ledger import Ledger
from investment_monitor.robo.config import ManagerConfig
from investment_monitor.robo.models import AccountState, OrderSide, ProposedOrder

HELD = "held"
# Treasury bill fund that holds idle cash. It counts as cash, not as a holding.
PARKING = "SGOV"
# Public refuses a smaller order for part of a share. Only the sale of all shares may be smaller.
MIN_ORDER = Decimal("5")
# A smaller change of the parked amount, as a fraction of the account, is not worth an order.
_PARKING_MIN_CHANGE = Decimal("0.02")


@dataclass
class Call:
    """One buy, sell or hold decision from the manager, and what became of it."""

    ticker: str
    action: str
    reason: str
    invalidation: str = ""
    outcome: str = HELD


@dataclass
class Plan:
    calls: list[Call] = field(default_factory=list)
    orders: list[tuple[Call, ProposedOrder]] = field(default_factory=list)


def drawdown_stop(values: list[float], limit: float) -> bool:
    """True once any value is ``limit`` or more below the highest value before it.

    The stop latches: a later recovery does not clear it. Only a new measuring period
    (``investment-robo resume-buying``) does.
    """
    peak = 0.0
    for value in values:
        peak = max(peak, value)
        if peak > 0 and value <= peak * (1 - limit):
            return True
    return False


def build_plan(
    calls: list[Call],
    account: AccountState,
    ledger: Ledger,
    candidates: set[str],
    config: ManagerConfig,
    engine: dict[str, float],
    *,
    now: datetime,
    buys_this_week: int,
    buys_stopped: bool,
) -> Plan:
    """Turn the manager's calls into orders. Sells come first; both sides keep call order."""
    plan = Plan(calls=calls)
    tickers = [c.ticker for c in calls]
    held = {p.symbol for p in account.positions} - {PARKING}

    for call in calls:
        if tickers.count(call.ticker) > 1:
            call.outcome = "duplicate_call"
        elif call.ticker not in held | candidates:
            call.outcome = "not_offered"

    for call in calls:
        if call.action == "sell" and call.outcome == HELD:
            call.outcome = _sell_block(call.ticker, account, ledger, engine, now)
            if not call.outcome:
                position = account.get_position(call.ticker)
                plan.orders.append((call, ProposedOrder(
                    symbol=call.ticker, side=OrderSide.SELL, quantity=position.quantity,
                    reason=call.reason[:500], source="llm",
                )))

    total = account.total_value
    size = (total * _dec(engine["position_pct"])).quantize(Decimal("0.01"), ROUND_DOWN)
    ready = account.settled_cash
    spendable = ready + parked_value(account) - total * _dec(engine["cash_reserve_pct"])
    for call in calls:
        if call.action != "buy" or call.outcome != HELD:
            continue
        sold = ledger.last_sold.get(call.ticker)
        if buys_stopped:
            call.outcome = "drawdown_stop"
        elif call.ticker in held or call.ticker in ledger.pending_buys or _bought_lately(
            ledger, call.ticker, now
        ):
            call.outcome = "already_held"
        elif sold and now - sold < timedelta(days=engine["reentry_cooldown_days"]):
            call.outcome = "reentry_cooldown"
        elif buys_this_week >= config.max_new_buys_per_week:
            call.outcome = "weekly_buy_limit"
        elif size < MIN_ORDER:
            call.outcome = "below_minimum_order"
        elif size > spendable:
            call.outcome = "cash_reserve"
        elif size > ready:
            call.outcome = "cash_not_ready"  # too much of it is parked
        else:
            call.outcome = ""
            buys_this_week += 1
            spendable -= size
            ready -= size
            plan.orders.append((call, ProposedOrder(
                symbol=call.ticker, side=OrderSide.BUY, notional=size,
                reason=call.reason[:500], source="llm",
            )))
    return plan


def parked_value(account: AccountState) -> Decimal:
    position = account.get_position(PARKING)
    return position.market_value if position else Decimal("0")


def parking_order(
    target_pct: float, account: AccountState, ledger: Ledger, price: Decimal | None,
    cash: Decimal,
) -> ProposedOrder | None:
    """The order that brings parked cash to ``target_pct`` of the account, if one is needed.

    ``cash`` is what the stock buys of this run leave. Only shares the bot bought are sold.
    """
    if not price or PARKING in ledger.pending_buys:
        return None
    position, holding = account.get_position(PARKING), ledger.holdings.get(PARKING)
    shares = min(position.quantity, holding.quantity) if position and holding else Decimal("0")
    total = account.total_value
    target = total * min(max(_dec(target_pct), Decimal("0")), Decimal("100")) / 100
    change = target - shares * price
    smallest = max(total * _PARKING_MIN_CHANGE, MIN_ORDER)
    reason = f"Keep {target / total:.0%} of the account in {PARKING}, where idle cash earns interest."
    if change > 0:
        amount = min(change, cash).quantize(Decimal("0.01"), ROUND_DOWN)
        if amount < smallest:
            return None
        return ProposedOrder(symbol=PARKING, side=OrderSide.BUY, notional=amount,
                             reason=reason, source="llm")
    if target == 0:
        quantity = shares
    elif -change >= smallest:
        quantity = (-change / price).quantize(Decimal("0.00001"), ROUND_DOWN)
    else:
        return None
    if quantity <= 0:
        return None
    return ProposedOrder(symbol=PARKING, side=OrderSide.SELL, quantity=quantity,
                         reason=reason, source="llm")


def _bought_lately(ledger: Ledger, ticker: str, now: datetime) -> bool:
    """A fresh fill can be missing from the account snapshot for a short time."""
    holding = ledger.holdings.get(ticker)
    return holding is not None and now - holding.opened_at < timedelta(days=2)


def _sell_block(
    ticker: str, account: AccountState, ledger: Ledger, engine: dict[str, float], now: datetime
) -> str:
    """The code of the limit that blocks this sell, or an empty string."""
    position = account.get_position(ticker)
    if position is None:
        return "not_held"
    holding = ledger.holdings.get(ticker)
    if holding is None:
        return "not_bought_by_bot"
    if now - holding.opened_at >= timedelta(days=engine["min_hold_days"]):
        return ""
    change = position.unrealized_return
    if change is not None and change >= _dec(engine["take_profit_min_gain_pct"]):
        return ""
    if change is not None and change <= -_dec(engine["early_exit_loss_pct"]):
        return ""
    return "min_hold"


def _dec(value: float) -> Decimal:
    return Decimal(str(value))
