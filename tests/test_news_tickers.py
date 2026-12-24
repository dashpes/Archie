"""Tickers from feed tags, and headlines for a named list of tickers."""

import asyncio
from unittest.mock import patch

from sqlalchemy import select

from investment_monitor.collectors.news import NewsCollector
from investment_monitor.config import Settings
from investment_monitor.storage import NewsItem, get_session, init_db


def _stored(tmp_path, entries, run):
    init_db(tmp_path / "n.db")
    with get_session() as session:
        collector = NewsCollector(session, Settings(_env_file=None))
        with patch.object(collector, "_parse_feed", side_effect=entries):
            asyncio.run(run(collector))
    with get_session() as session:
        return sorted(n.ticker for n in session.scalars(select(NewsItem)))


def test_seeking_alpha_tickers_come_from_the_tags(tmp_path):
    entry = {"link": "https://x/1", "title": "GE wins a contract",
             "tags": [{"term": "ge"}, {"term": "ge:ca"}, {"term": "brk.b"}, {"term": "us-news"}]}
    assert _stored(tmp_path, [[entry]], lambda c: c.collect_all()) == ["BRK-B", "GE"]


def test_one_article_counts_for_each_ticker_and_a_failed_feed_is_skipped(tmp_path):
    entry = {"link": "https://x/2", "title": "Apple vs. Broadcom"}
    feeds = [[entry, entry], RuntimeError("503"), [entry]]
    stored = _stored(tmp_path, feeds, lambda c: c.collect_headlines(["AAPL", "BAD", "AVGO"]))
    assert stored == ["AAPL", "AVGO"]
