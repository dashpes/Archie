"""Market indicators for the briefing, from a fake Yahoo answer."""

from datetime import date

import pandas as pd
import pytest

from investment_monitor.manager import market

TODAY = date(2026, 12, 23)


def yahoo(monkeypatch, series: dict[str, dict[str, float | None]]):
    frame = pd.DataFrame({(s, "Close"): pd.Series(v, dtype=float) for s, v in series.items()})
    frame.index = pd.to_datetime(frame.index)
    monkeypatch.setattr(market.yf, "download", lambda **_kw: frame.sort_index())


def test_levels_and_range(monkeypatch):
    yahoo(monkeypatch, {"CL=F": {
        "2025-12-22": 57.0, "2026-09-22": 70.0, "2026-11-20": 90.0,
        "2026-11-24": 79.0, "2026-12-21": 84.336, "2026-12-22": None, "2026-12-23": 81.43,
    }})
    assert market.yahoo_indicators(TODAY) == {"wti_crude_usd_per_barrel": {
        "date": "2026-12-23", "latest": 81.43, "30_day_low": 79.0, "30_day_high": 84.34,
        "1_month_ago": 90.0, "3_months_ago": 70.0, "12_months_ago": 57.0,
    }}


def test_an_old_level_is_left_out(monkeypatch):
    yahoo(monkeypatch, {"GC=F": {"2026-12-10": 3600.0}, "^VIX": {"2026-12-22": 17.0}})
    assert list(market.yahoo_indicators(TODAY)) == ["vix_volatility_index"]


@pytest.mark.parametrize("answer", [None, pd.DataFrame(), ConnectionError("down")])
def test_a_failure_does_not_stop_the_decision(monkeypatch, answer):
    def download(**_kw):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(market.yf, "download", download)
    assert market.yahoo_indicators(TODAY) == {}
