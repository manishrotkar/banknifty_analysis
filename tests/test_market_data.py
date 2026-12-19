"""Offline tests for Fyers credential discovery and live-chain normalisation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "src"), str(ROOT / "webapp"), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from chain.fyers_client import FyersReadOnlyClient  # noqa: E402
from chain.market_data import MarketData  # noqa: E402


def _response() -> dict:
    return {
        "expiryData": [
            {"date": "23-10-2026", "expiry": "1792737000", "expiry_flag": "W"},
            {"date": "30-10-2026", "expiry": "1793341800", "expiry_flag": "W"},
        ],
        "optionsChain": [
            {"option_type": "", "ltp": 48530.0},
            {"option_type": "CE", "strike_price": 48400, "ltp": 180, "volume": 11, "oi": 101, "oich": 3,
             "greeks": {"iv": 14.2, "delta": 0.6, "gamma": 0.01, "theta": -2.1, "vega": 4.0}},
            {"option_type": "PE", "strike_price": 48400, "ltp": 90, "volume": 12, "oi": 102, "oich": -2,
             "greeks": {"iv": 15.2, "delta": -0.4, "gamma": 0.01, "theta": -2.2, "vega": 4.1}},
            {"option_type": "CE", "strike_price": 48500, "ltp": 120, "volume": 13, "oi": 103, "oich": 4,
             "greeks": {"iv": 14.5, "delta": 0.5, "gamma": 0.02, "theta": -2.3, "vega": 4.2}},
            {"option_type": "PE", "strike_price": 48500, "ltp": 110, "volume": 14, "oi": 104, "oich": -1,
             "greeks": {"iv": 15.5, "delta": -0.5, "gamma": 0.02, "theta": -2.4, "vega": 4.3}},
        ],
    }


def test_fyers_credentials_load_from_existing_file_layout() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env_file = root / ".env"
        token_file = root / "access.txt"
        env_file.write_text("FYERS_APP_ID=test-app\n", encoding="utf-8")
        token_file.write_text("test-token\n", encoding="utf-8")
        client = FyersReadOnlyClient(env_files=(env_file,), token_files=(token_file,))
        assert client.available is True
        assert client.ORDER_CAPABLE is False


def test_live_chain_normalisation_preserves_canonical_shape() -> None:
    data = _response()
    payload = MarketData._normalise_live_chain(data, data["expiryData"][0])
    assert payload["data_source"] == "LIVE"
    assert payload["is_demo_expiry"] is False
    assert payload["expiry"] == "23-10-2026"
    assert payload["spot"] == 48530.0
    assert payload["atm"] == 48500
    assert payload["strike_step"] == 100
    assert [row["strike"] for row in payload["rows"]] == [48400, 48500]
    assert payload["rows"][1]["is_atm"] is True
    assert payload["summary"]["ce_total_oi"] == 204
    assert payload["summary"]["pe_total_oi"] == 206


def test_live_expiry_selection_rejects_unknown_expiry() -> None:
    try:
        MarketData._select_expiry(_response()["expiryData"], "01-01-2099")
    except ValueError as exc:
        assert "not available" in str(exc)
    else:
        raise AssertionError("expected unknown live expiry to be rejected")


def test_api_rejects_unsupported_stock_option_chain() -> None:
    import os
    import django
    from django.test import Client

    os.environ.setdefault(
        "DJANGO_SETTINGS_MODULE", "isoquant_django.settings"
    )
    if not django.apps.apps.ready:
        django.setup()

    client = Client()
    response = client.get("/api/option-chain/?symbol=SBIN")
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "unsupported_symbol"
    assert payload["requested_symbol"] == "SBIN"
    assert payload["supported_symbols"] == ["BANKNIFTY"]


def test_api_rejects_unknown_option_chain_symbol() -> None:
    import os
    import django
    from django.test import Client

    os.environ.setdefault(
        "DJANGO_SETTINGS_MODULE", "isoquant_django.settings"
    )
    if not django.apps.apps.ready:
        django.setup()

    response = Client().get("/api/option-chain/?symbol=UNKNOWN")
    assert response.status_code == 400
    assert response.json()["error"] == "unsupported_symbol"


def test_api_rejects_unsupported_stock_option_chain() -> None:
    import os
    import django
    from django.test import Client

    os.environ.setdefault(
        "DJANGO_SETTINGS_MODULE", "isoquant_django.settings"
    )
    if not django.apps.apps.ready:
        django.setup()

    client = Client()
    response = client.get("/api/option-chain/?symbol=SBIN")
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "unsupported_symbol"
    assert payload["requested_symbol"] == "SBIN"
    assert payload["supported_symbols"] == ["BANKNIFTY"]


def test_api_rejects_unknown_option_chain_symbol() -> None:
    import os
    import django
    from django.test import Client

    os.environ.setdefault(
        "DJANGO_SETTINGS_MODULE", "isoquant_django.settings"
    )
    if not django.apps.apps.ready:
        django.setup()

    response = Client().get("/api/option-chain/?symbol=UNKNOWN")
    assert response.status_code == 400
    assert response.json()["error"] == "unsupported_symbol"
