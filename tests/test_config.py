"""Tests for src/isoquant/config.py — stdlib only (run directly or via pytest)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isoquant.config import (  # noqa: E402
    AppConfig,
    ConfigError,
    SymbolConfig,
    load_config,
    validate_config_payload,
)

VALID_ENTRY = {
    "symbol": "BANKNIFTY",
    "kind": "index",
    "exchange": "NSE",
    "lot_size": 15,
    "strike_step": 100,
    "expiries": [],
}


def test_validate_ok() -> None:
    app = validate_config_payload({"symbols": [VALID_ENTRY]})
    assert isinstance(app, AppConfig)
    assert set(app.symbols) == {"BANKNIFTY"}
    cfg = app.get("BANKNIFTY")
    assert cfg.symbol == "BANKNIFTY" and cfg.kind == "index" and cfg.exchange == "NSE"
    assert cfg.lot_size == 15 and cfg.strike_step == 100 and cfg.expiries == []


def test_reject_missing_top_key() -> None:
    for bad in ({}, {"symboles": [VALID_ENTRY]}):
        try:
            validate_config_payload(bad)
        except ConfigError as exc:
            assert "symbols" in str(exc)
        else:
            raise AssertionError("expected ConfigError for missing 'symbols'")


def test_reject_missing_symbol_keys() -> None:
    incomplete = {k: v for k, v in VALID_ENTRY.items() if k not in ("lot_size", "strike_step", "expiries")}
    try:
        validate_config_payload({"symbols": [incomplete]})
    except ConfigError as exc:
        assert "missing keys" in str(exc) and "lot_size" in str(exc)
    else:
        raise AssertionError("expected ConfigError for incomplete symbol entry")


def test_reject_bad_values() -> None:
    for field, value in (
        ("kind", "fund"),
        ("kind", ""),
        ("exchange", ""),
        ("lot_size", 0),
        ("lot_size", -15),
        ("lot_size", True),   # bool is an int subclass — must be rejected
        ("lot_size", 15.0),
        ("strike_step", -100),
        ("strike_step", 1.5),
        ("strike_step", 0),
        ("expiries", ["2026-01-29", ""]),
        ("expiries", "2026-01-29"),
    ):
        entry = dict(VALID_ENTRY, **{field: value})
        try:
            validate_config_payload({"symbols": [entry]})
        except ConfigError:
            pass
        else:
            raise AssertionError(f"expected ConfigError for {field}={value!r}")


def test_reject_duplicate_symbol() -> None:
    dup = {"symbols": [VALID_ENTRY, dict(VALID_ENTRY)]}
    try:
        validate_config_payload(dup)
    except ConfigError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("expected ConfigError for duplicate symbol")


def test_reject_non_object_entry() -> None:
    try:
        validate_config_payload({"symbols": ["BANKNIFTY"]})
    except ConfigError as exc:
        assert "expected an object" in str(exc)
    else:
        raise AssertionError("expected ConfigError for non-object symbol entry")


def test_load_config_roundtrip() -> None:
    fd, name = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"symbols": [VALID_ENTRY]}, fh)
        app = load_config(name)
        assert isinstance(app.get("BANKNIFTY"), SymbolConfig)
    finally:
        os.remove(name)


def test_load_config_missing_file() -> None:
    try:
        load_config(Path("no/such/file.json"))
    except ConfigError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("expected ConfigError for missing file")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {name}")
    print("ALL PASS" if failures == 0 else f"{failures} FAILURE(S)")
    sys.exit(1 if failures else 0)


def test_stock_can_have_unverified_derivative_metadata() -> None:
    stock = {
        "symbol": "SBIN",
        "kind": "stock",
        "exchange": "NSE",
        "lot_size": None,
        "strike_step": None,
        "expiries": [],
    }
    app = validate_config_payload({"symbols": [stock]})
    cfg = app.get("SBIN")
    assert cfg.kind == "stock"
    assert cfg.lot_size is None
    assert cfg.strike_step is None
    assert cfg.expiries == []


def test_index_cannot_have_missing_derivative_metadata() -> None:
    invalid = dict(VALID_ENTRY, lot_size=None)
    try:
        validate_config_payload({"symbols": [invalid]})
    except ConfigError:
        pass
    else:
        raise AssertionError("index lot_size must remain a positive integer")


def test_real_symbol_config_contains_expected_universe() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app = load_config(project_root / "configs" / "symbols.json")
    expected = {
        "BANKNIFTY", "SBIN", "PNB", "KOTAKBANK", "INDUSINDBK",
        "IDFCFIRSTB", "ICICIBANK", "HDFCBANK", "FEDERALBNK",
        "CANBK", "BANKBARODA", "AXISBANK",
    }
    assert set(app.symbols) == expected
    assert app.get("BANKNIFTY").lot_size == 15
    assert app.get("BANKNIFTY").strike_step == 100
    for symbol in expected - {"BANKNIFTY"}:
        stock = app.get(symbol)
        assert stock.kind == "stock"
        assert stock.lot_size is None
        assert stock.strike_step is None


def test_stock_can_have_unverified_derivative_metadata() -> None:
    stock = {
        "symbol": "SBIN",
        "kind": "stock",
        "exchange": "NSE",
        "lot_size": None,
        "strike_step": None,
        "expiries": [],
    }
    app = validate_config_payload({"symbols": [stock]})
    cfg = app.get("SBIN")
    assert cfg.kind == "stock"
    assert cfg.lot_size is None
    assert cfg.strike_step is None
    assert cfg.expiries == []


def test_index_cannot_have_missing_derivative_metadata() -> None:
    invalid = dict(VALID_ENTRY, lot_size=None)
    try:
        validate_config_payload({"symbols": [invalid]})
    except ConfigError:
        pass
    else:
        raise AssertionError("index lot_size must remain a positive integer")


def test_real_symbol_config_contains_expected_universe() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app = load_config(project_root / "configs" / "symbols.json")
    expected = {
        "BANKNIFTY", "SBIN", "PNB", "KOTAKBANK", "INDUSINDBK",
        "IDFCFIRSTB", "ICICIBANK", "HDFCBANK", "FEDERALBNK",
        "CANBK", "BANKBARODA", "AXISBANK",
    }
    assert set(app.symbols) == expected
    assert app.get("BANKNIFTY").lot_size == 15
    assert app.get("BANKNIFTY").strike_step == 100
    for symbol in expected - {"BANKNIFTY"}:
        stock = app.get(symbol)
        assert stock.kind == "stock"
        assert stock.lot_size is None
        assert stock.strike_step is None
