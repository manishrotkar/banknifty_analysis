"""Contract tests for the dashboard-specific refresh endpoints."""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "src"), str(ROOT / "webapp"), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def _client():
    import django
    from django.test import Client

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "isoquant_django.settings")
    if not django.apps.apps.ready:
        django.setup()
    return Client()


def test_futures_dashboard_refresh_is_post_only_and_returns_provider_results():
    client = _client()
    with patch("chain.views.refresh_current_futures", return_value={
        "status": "success",
        "data_source": "FYERS",
        "succeeded": 12,
        "failed": 0,
        "skipped": 0,
        "inserted": 24,
        "updated": 36,
        "results": [{"underlying": "BANKNIFTY", "status": "success"}],
    }):
        response = client.post("/api/futures/refresh/")

    assert response.status_code == 200
    assert response.json()["data_source"] == "FYERS"
    assert response.json()["updated"] == 36
    assert client.get("/api/futures/refresh/").status_code == 405


def test_options_dashboard_refresh_returns_fyers_result_without_demo_label():
    client = _client()
    with patch("options_store.importer.refresh_all_options", return_value={
        "source": "FYERS",
        "succeeded": 11,
        "failed": 1,
        "inserted": 220,
        "results": [{"underlying": "SBIN", "status": "success"}],
    }):
        response = client.post("/api/options/refresh/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "partial"
    assert payload["data_source"] == "FYERS"
    assert "DEMO" not in payload["data_source"]


def test_options_refresh_uses_only_the_current_calendar_month():
    from options_store.importer import _current_month_expiry

    selected = _current_month_expiry([
        {"date": "23-10-2026", "expiry": "weekly"},
        {"date": "30-10-2026", "expiry": "monthly"},
        {"date": "27-11-2026", "expiry": "next-month"},
        {"date": "16-10-2026", "expiry": "expired"},
    ], date(2026, 10, 22))

    assert selected == (date(2026, 10, 30), "monthly")
