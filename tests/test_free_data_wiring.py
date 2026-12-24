"""Tests for the wiring of the free data sources. No network."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from investment_monitor import broad_collect
from investment_monitor.broad_collect import FINRA_SOURCES, run_broad_collection
from investment_monitor.collectors.base import CollectorResult
from investment_monitor.config import Settings
from investment_monitor.storage import ShortVolume, get_session, init_db


def _settings(tmp_path, **kw):
    return Settings(_env_file=None, db_path=tmp_path / "t.db", **kw)


def _ok(name="x"):
    now = datetime.now()
    return CollectorResult(collector_name=name, success=True, records_collected=0, errors=[],
                           started_at=now, finished_at=now)


async def test_finra_sources_are_skipped_without_a_credential(tmp_path):
    with patch.object(broad_collect, "collect_source", AsyncMock(return_value=_ok())) as run:
        assert await run_broad_collection(_settings(tmp_path), sources=FINRA_SOURCES) == []
        run.assert_not_called()
        full = _settings(tmp_path, finra_client_id="id", finra_client_secret="secret")
        assert len(await run_broad_collection(full, sources=FINRA_SOURCES)) == 2


@pytest.mark.parametrize(("has_history", "days"), [(False, 25), (True, 5)])
async def test_short_volume_reads_more_days_on_the_first_run(tmp_path, has_history, days):
    settings = _settings(tmp_path, finra_client_id="id", finra_client_secret="secret")
    init_db(settings.db_path)
    if has_history:
        day = datetime(2026, 12, 22)
        with get_session() as s:
            s.add(ShortVolume(ticker="AAPL", trade_date=day.date(), short_volume=1.0,
                              short_exempt_volume=0.0, total_volume=2.0, published_at=day))
    with patch.object(
        broad_collect.ShortVolumeCollector, "collect_all", AsyncMock(return_value=_ok())
    ) as run:
        await broad_collect.collect_source("short_volume", settings)
    run.assert_awaited_once_with(days_back=days)


def test_collect_options_without_a_token_does_nothing(tmp_path):
    from investment_monitor.robo import cli

    with patch.object(cli, "get_settings", return_value=_settings(tmp_path, public_api_token="")), \
            patch.object(cli, "_load_config"), patch.object(cli, "PublicBroker") as broker:
        out = CliRunner().invoke(cli.app, ["collect-options"])
    assert out.exit_code == 0 and "PUBLIC_API_TOKEN is not set" in out.output
    broker.assert_not_called()


def test_collect_options_asks_for_the_candidates(tmp_path):
    from investment_monitor.manager import context
    from investment_monitor.robo import cli
    from investment_monitor.robo.config import RoboConfig

    settings = _settings(tmp_path, public_api_token="token")
    with patch.object(cli, "get_settings", return_value=settings), \
            patch.object(cli, "_load_config", return_value=RoboConfig()), \
            patch.object(cli, "PublicBroker"), \
            patch.object(context, "pick_candidates", return_value=["AAPL"]), \
            patch("investment_monitor.collectors.options.OptionsCollector.collect_all",
                  AsyncMock(return_value=_ok())) as run:
        out = CliRunner().invoke(cli.app, ["collect-options"])
    assert out.exit_code == 0, out.output
    run.assert_awaited_once_with(["AAPL"])
