"""Quotes and splits from Yahoo Finance, for the paper account and the benchmark."""

from __future__ import annotations

import asyncio
from datetime import date, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import yfinance as yf
from loguru import logger

from investment_monitor.collectors.news import NewsCollector
from investment_monitor.config import Settings
from investment_monitor.storage import Price, get_session

ET = ZoneInfo("America/New_York")

Splits = dict[str, list[tuple[date, Decimal]]]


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


def store_headlines(settings: Settings, tickers: list[str]) -> None:
    """Fetch the latest headlines for the names in the briefing. A failure is not fatal."""
    try:
        with get_session() as session:
            added = asyncio.run(NewsCollector(session, settings).collect_headlines(tickers))
        logger.info("stored {n} new headlines for {t} names", n=added, t=len(tickers))
    except Exception as exc:  # noqa: BLE001 - old headlines are better than no decision
        logger.warning("headlines failed: {e}", e=exc)


def yahoo_splits(tickers: list[str]) -> Splits:
    """Splits of the last five years per ticker, as (date, ratio).

    A ticker that Yahoo cannot supply is left out. An empty list means "read, no splits",
    so a caller can tell a failed read from a stock that never split.
    """
    if not tickers:
        return {}
    data = yf.download(
        tickers=sorted(set(tickers)), period="5y", interval="1d", group_by="ticker",
        actions=True, progress=False, threads=True, auto_adjust=False,
    )
    out: Splits = {}
    if data is None or data.empty:
        return out
    for ticker in set(tickers):
        if ticker not in data.columns.get_level_values(0) or data[ticker]["Close"].dropna().empty:
            continue
        ratios = data[ticker]["Stock Splits"].dropna()
        out[ticker] = [(ts.date(), Decimal(str(r))) for ts, r in ratios[ratios > 0].items()]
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
