"""Tests for deterministic DEMO strategy analysis."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "src"), str(ROOT / "webapp"), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from chain.demo_data import DemoChainEngine  # noqa: E402
from chain.strategy_builder import StrategyBuilder  # noqa: E402


def _write_cfg(tmp: str, expiries: list[str]) -> str:
    fd, path = tempfile.mkstemp(suffix=".json", dir=tmp)
    payload = {
        "symbols": [{
            "symbol": "BANKNIFTY",
            "kind": "index",
            "exchange": "NSE",
            "lot_size": 15,
            "strike_step": 100,
            "expiries": expiries,
        }]
    }
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def _builder(tmp: str) -> StrategyBuilder:
    return StrategyBuilder(DemoChainEngine(_write_cfg(tmp, ["2026-01-29"])))


def test_bull_call_spread_has_bounded_payoff() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        builder = _builder(tmp)
        result = builder.analyze({
            "name": "Bull call spread",
            "expiry": "2026-01-29",
            "legs": [
                {"side": "BUY", "option_type": "CE", "strike": 48000, "quantity": 1},
                {"side": "SELL", "option_type": "CE", "strike": 49000, "quantity": 1},
            ],
        })
        assert result.max_profit is not None
        assert result.max_loss is not None
        assert result.margin_estimate == result.max_loss
        assert result.breakeven == result.breakevens[0]
        assert 48000 <= result.breakeven <= 49000
        assert result.max_profit >= 0 and result.max_loss >= 0


def test_unhedged_short_call_reports_unlimited_downside() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = _builder(tmp).analyze({
            "expiry": "2026-01-29",
            "legs": [
                {"side": "SELL", "option_type": "CE", "strike": 48500, "quantity": 1},
            ],
        })
        assert result.max_loss is None
        assert result.margin_estimate is None
        assert result.max_profit is not None
        assert result.breakeven is not None and result.breakeven > 48500


def test_empty_config_uses_implicit_demo_expiry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        builder = StrategyBuilder(DemoChainEngine(_write_cfg(tmp, [])))
        result = builder.analyze({
            "legs": [
                {"side": "BUY", "option_type": "PE", "strike": 48500, "quantity": 1},
            ],
        })
        assert result.legs[0].expiry == "DEMO"


def test_invalid_strategy_input_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        builder = _builder(tmp)
        bad_payloads = [
            {"expiry": "2026-01-29", "legs": []},
            {"expiry": "2026-01-29", "legs": [{"side": "HOLD", "option_type": "CE", "strike": 48500, "quantity": 1}]},
            {"expiry": "2026-01-29", "legs": [{"side": "BUY", "option_type": "CE", "strike": 48550, "quantity": 1}]},
            {"expiry": "2026-01-29", "legs": [{"side": "BUY", "option_type": "CE", "strike": 48500, "quantity": 0}]},
        ]
        for payload in bad_payloads:
            try:
                builder.analyze(payload)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {payload!r}")
