"""Quotes, splits and market indicators from Yahoo Finance."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import yfinance as yf
from loguru import logger

from investment_monitor.collectors.news import NewsCollector
from investment_monitor.config import Settings
from investment_monitor.storage import Price, get_session

ET = ZoneInfo("America/New_York")

Splits = dict[str, list[tuple[date, Decimal]]]
Dividends = dict[str, list[tuple[date, Decimal]]]

# Yahoo symbol -> name in the briefing. The commodities are front-month futures.
INDICATORS = {
    "CL=F": "wti_crude_usd_per_barrel",
    "NG=F": "natural_gas_usd_per_mmbtu",
    "GC=F": "gold_usd_per_ounce",
    "HG=F": "copper_usd_per_pound",
    "^IRX": "treasury_3_month_yield_pct",
    "^TNX": "treasury_10_year_yield_pct",
    "DX-Y.NYB": "us_dollar_index",
    "^VIX": "vix_volatility_index",
    "^GSPC": "sp500_index",
}
_INDICATOR_MAX_AGE_DAYS = 5


def yahoo_quotes(tickers: list[str], today: date) -> dict[str, Decimal]:
    """Latest regular-hours price per ticker. A ticker with no trade today is left out."""
    if not tickers:
        return {}
    data = yf.download(
        tickers=sorted(set(tickers)), period="1d", interval="1m", group_by="ticker",
        progress=False, threads=True, auto_adjust=False,
    )
    out: dict[str, Decimal] = {}
    if data is None or data.empty:
        return out
    for ticker in set(tickers):
        if ticker not in data.columns.get_level_values(0):
            continue
        closes = data[ticker]["Close"].dropna()
        if closes.empty or closes.index[-1].tz_convert("America/New_York").date() != today:
            continue
        out[ticker] = Decimal(str(round(float(closes.iloc[-1]), 4)))
    return out


def yahoo_indicators(today: date) -> dict[str, dict]:
    """Level, 30-day range and past levels of each market indicator.

    A failure is not fatal. An indicator that is missing or old is left out, so that the
    manager never reads an old level as the current one.
    """
    out: dict[str, dict] = {}
    try:
        data = yf.download(
            tickers=list(INDICATORS), start=today - timedelta(days=380), interval="1d",
            group_by="ticker", progress=False, threads=True, auto_adjust=False,
        )
        for symbol, name in INDICATORS.items():
            if data is None or symbol not in data.columns.get_level_values(0):
                continue
            closes = {ts.date(): float(v) for ts, v in data[symbol]["Close"].dropna().items()}
            if closes and max(closes) >= today - timedelta(days=_INDICATOR_MAX_AGE_DAYS):
                out[name] = _summary(closes, today)
    except Exception as exc:  # noqa: BLE001 - a decision without indicators is still possible
        logger.warning("market indicators failed: {e}", e=exc)
    missing = sorted(set(INDICATORS.values()) - set(out))
    if missing:
        logger.warning("no current value for {m}", m=", ".join(missing))
    return out


def _summary(closes: dict[date, float], today: date) -> dict:
    """Levels, not changes, so that yields and prices read the same way."""
    recent = [v for day, v in closes.items() if day >= today - timedelta(days=30)]
    last = max(closes)
    out = {
        "date": str(last), "latest": round(closes[last], 2),
        "30_day_low": round(min(recent), 2), "30_day_high": round(max(recent), 2),
    }
    for label, days in (("1_month_ago", 30), ("3_months_ago", 91), ("12_months_ago", 365)):
        earlier = [day for day in closes if day <= today - timedelta(days=days)]
        if earlier:
            out[label] = round(closes[max(earlier)], 2)
    return out


def store_headlines(settings: Settings, tickers: list[str]) -> None:
    """Fetch the latest headlines for the names in the briefing. A failure is not fatal."""
    try:
        with get_session() as session:
            added = asyncio.run(NewsCollector(session, settings).collect_headlines(tickers))
        logger.info("stored {n} new headlines for {t} names", n=added, t=len(tickers))
    except Exception as exc:  # noqa: BLE001 - old headlines are better than no decision
        logger.warning("headlines failed: {e}", e=exc)


def yahoo_splits(tickers: list[str]) -> Splits:
    """Splits of the last five years per ticker, as (date, ratio)."""
    return _events(tickers, "Stock Splits")


def yahoo_dividends(tickers: list[str]) -> Dividends:
    """Dividends of the last five years, as (ex-date, dollars for one share of today)."""
    return _events(tickers, "Dividends")


def _events(tickers: list[str], column: str) -> dict[str, list[tuple[date, Decimal]]]:
    """A ticker that Yahoo cannot supply is left out. An empty list means "read, none",
    so a caller can tell a failed read from a stock that never had the event.
    """
    if not tickers:
        return {}
    data = yf.download(
        tickers=sorted(set(tickers)), period="5y", interval="1d", group_by="ticker",
        actions=True, progress=False, threads=True, auto_adjust=False,
    )
    out: dict[str, list[tuple[date, Decimal]]] = {}
    if data is None or data.empty:
        return out
    for ticker in set(tickers):
        if ticker not in data.columns.get_level_values(0) or data[ticker]["Close"].dropna().empty:
            continue
        values = data[ticker][column].dropna()
        out[ticker] = [(ts.date(), Decimal(str(v))) for ts, v in values[values > 0].items()]
    return out


def split_factor(splits: Splits, ticker: str, since: date) -> Decimal:
    """Shares today for one share held at the close of ``since``."""
    factor = Decimal("1")
    for day, ratio in splits.get(ticker, []):
        if day > since:
            factor *= ratio
    return factor


def close_today_units(row: Price, splits: Splits) -> float:
    """A stored close, per share as shares count today.

    Yahoo restates all history when a stock splits, so a stored close already includes
    every split up to the day it was fetched, not the day it is for.
    """
    fetched = row.created_at.replace(tzinfo=timezone.utc).astimezone(ET).date()
    return row.close / float(split_factor(splits, row.ticker, fetched))
