"""Tests for webapp/chain/demo_data.py — the DEMO option-chain engine.

Stdlib only. Each test builds its own config file and an isolated engine
instance, so no Django settings are needed.

Covers:
  - chain generation with EMPTY configured expiries
  - chain generation with a CONFIGURED demo expiry
  - invalid expiry handling (including with an empty configured list)
  - expected number of strike rows and CE/PE values
  - PCR and Max Pain output
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "webapp"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chain.demo_data import (  # noqa: E402
    AtmContext,
    DEMO_TTM_FAR,
    DEMO_TTM_NEAR,
    DemoChainEngine,
    FALLBACK_SYMBOLS,
    _demo_rand,
)

STEPS = 11   # ATM +/- 5 strikes
SIDES = ("CE", "PE")


def _write_cfg(tmp: str, expiries: list[str]) -> str:
    payload = {
        "symbols": [
            {
                "symbol": "BANKNIFTY",
                "kind": "index",
                "exchange": "NSE",
                "lot_size": 15,
                "strike_step": 100,
                "expiries": expiries,
            }
        ]
    }
    fd, path = tempfile.mkstemp(suffix=".json", dir=tmp)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


def _assert_contract_shape(c: dict) -> None:
    expected = {
        "side", "ltp", "volume", "open_interest", "change_in_oi",
        "iv", "delta", "gamma", "theta", "vega",
    }
    assert expected <= c.keys(), f"missing fields: {expected - c.keys()}"
    assert c["side"] in SIDES
    assert isinstance(c["ltp"], float) and c["ltp"] >= 0
    assert isinstance(c["volume"], int) and c["volume"] >= 0
    assert isinstance(c["open_interest"], int) and c["open_interest"] >= 0
    assert isinstance(c["iv"], float) and c["iv"] > 0
    assert -1.0 <= c["delta"] <= 1.0
    assert c["gamma"] >= 0.0
    assert c["theta"] <= 0.0
    assert c["vega"] >= 0.0


def _assert_payload_shape(payload: dict) -> None:
    assert payload["data_source"] == "DEMO"
    assert payload["is_demo_expiry"] is True
    assert "DEMO" in payload["note"].upper()
    for key in ("symbol", "exchange", "lot_size", "strike_step", "expiries",
                "expiry", "spot", "atm", "rows", "summary"):
        assert key in payload, f"missing top-level key {key!r}"
    summary = payload["summary"]
    for key in ("max_pain", "pcr", "ce_total_oi", "pe_total_oi",
                "ce_total_volume", "pe_total_volume", "atm_strike"):
        assert key in summary, f"missing summary key {key!r}"


# --- 1. empty configured expiries ------------------------------------------
def test_chain_with_empty_expiries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, []))
        assert eng.expiries == []
        payload = eng.chain()          # must not raise IndexError
        _assert_payload_shape(payload)
        assert payload["expiry"] == "DEMO"
        assert payload["expiries"] == []
        assert len(payload["rows"]) == STEPS
        for row in payload["rows"]:
            _assert_contract_shape(row["ce"])
            _assert_contract_shape(row["pe"])


def test_chain_with_empty_expiries_is_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        e1 = DemoChainEngine(_write_cfg(tmp, [])).chain()
        e2 = DemoChainEngine(_write_cfg(tmp, [])).chain()
        assert e1["rows"] == e2["rows"]
        assert e1["summary"] == e2["summary"]


def test_fallback_config_still_builds_chain() -> None:
    # Simulates a missing/unusable config file: engine must not crash.
    eng = DemoChainEngine(str(ROOT / "configs" / "__no_such_file__.json"))
    assert eng.demo_mode is True
    assert eng.expiries == FALLBACK_SYMBOLS["symbols"][0]["expiries"]
    payload = eng.chain()
    _assert_payload_shape(payload)
    assert payload["expiry"] == FALLBACK_SYMBOLS["symbols"][0]["expiries"][0]


# --- 2. chain with a configured demo expiry ---------------------------------
def test_chain_with_configured_expiry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29", "2026-02-26"]))
        assert eng.expiries == ["2026-01-29", "2026-02-26"]
        payload = eng.chain()                    # default -> first expiry
        _assert_payload_shape(payload)
        assert payload["expiry"] == "2026-01-29"
        payload2 = eng.chain("2026-02-26")       # explicit configured expiry
        _assert_payload_shape(payload2)
        assert payload2["expiry"] == "2026-02-26"
        for row in payload2["rows"]:
            _assert_contract_shape(row["ce"])
            _assert_contract_shape(row["pe"])


def test_chain_ttm_picks_near_and_far_tenor() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29", "2026-02-26"]))
        ctx = eng.context()
        near = eng._contract(48500, "CE", "2026-01-29", ctx)
        far = eng._contract(48500, "CE", "2026-02-26", ctx)
        assert eng._ttm("2026-01-29") == DEMO_TTM_NEAR
        assert eng._ttm("2026-02-26") == DEMO_TTM_FAR
        assert far["theta"] < near["theta"] < 0.0


def test_chain_rows_are_symmetric() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        payload = eng.chain("2026-01-29")
        for row in payload["rows"]:
            ce, pe = row["ce"], row["pe"]
            assert ce["side"] == "CE"
            assert pe["side"] == "PE"
            assert ce["iv"] != pe["iv"] or ce["ltp"] != pe["ltp"]
            assert ce["delta"] > 0 > pe["delta"]


# --- 3. invalid expiry handling ---------------------------------------------
def test_invalid_expiry_raises() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29", "2026-02-26"]))
        for bad in ("2026-01-30", "garbage", "", "2026-01-29x"):
            try:
                eng.chain(bad)
            except ValueError as exc:
                assert "not in the configured demo list" in str(exc)
            else:
                raise AssertionError(f"expected ValueError for expiry={bad!r}")


def test_invalid_expiry_message_lists_configured_expiries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        try:
            eng.chain("2030-01-01")
        except ValueError as exc:
            assert "2026-01-29" in str(exc)
        else:
            raise AssertionError("expected ValueError listing the configured expiry")


def test_empty_config_still_rejects_unknown_expiry() -> None:
    # With no configured expiries the engine falls back to "DEMO", but an
    # explicitly passed nonsense value must still be rejected.
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, []))
        try:
            eng.chain("2030-01-01")
        except ValueError as exc:
            assert "not in the configured demo list" in str(exc)
        else:
            raise AssertionError("expected ValueError for unknown expiry on empty list")


def test_expiry_with_empty_list_is_rejected() -> None:
    # "DEMO" is the synthetic fallback label, not a real expiry: asking for
    # it explicitly is treated as an invalid request.
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, []))
        try:
            eng.chain("DEMO")
        except ValueError as exc:
            assert "not in the configured demo list" in str(exc)
        else:
            raise AssertionError("expected ValueError for explicit 'DEMO' expiry")


# --- 4. rows: strike count and CE/PE values ----------------------------------
def test_row_count_and_strike_ladder() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        payload = eng.chain("2026-01-29")
        assert len(payload["rows"]) == STEPS
        strikes = [row["strike"] for row in payload["rows"]]
        assert strikes == [48000, 48100, 48200, 48300, 48400, 48500,
                           48600, 48700, 48800, 48900, 49000]
        atm_rows = [row for row in payload["rows"] if row["is_atm"]]
        assert len(atm_rows) == 1 and atm_rows[0]["strike"] == 48500
        assert payload["atm"] == 48500


def test_ce_pe_values_present_and_signs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        payload = eng.chain("2026-01-29")
        for row in payload["rows"]:
            ce, pe = row["ce"], row["pe"]
            assert ce["side"] == "CE" and pe["side"] == "PE"
            assert ce["open_interest"] != pe["open_interest"]
            assert ce["iv"] != pe["iv"]
            assert ce["delta"] > 0.0 and pe["delta"] < 0.0
            if row["strike"] == 48500:
                assert abs(ce["delta"] - 0.5) < 0.02
                assert abs(pe["delta"] + 0.5) < 0.02


def test_demo_rand_is_deterministic() -> None:
    assert _demo_rand(1) == _demo_rand(1)
    assert _demo_rand(1) != _demo_rand(2)
    assert 0.0 <= _demo_rand(999) < 1.0


# --- 5. PCR and Max Pain ------------------------------------------------------
def test_pcr_and_max_pain_match_totals() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        payload = eng.chain("2026-01-29")
        s = payload["summary"]
        ce_oi = sum(row["ce"]["open_interest"] for row in payload["rows"])
        pe_oi = sum(row["pe"]["open_interest"] for row in payload["rows"])
        ce_vol = sum(row["ce"]["volume"] for row in payload["rows"])
        pe_vol = sum(row["pe"]["volume"] for row in payload["rows"])
        assert s["ce_total_oi"] == ce_oi
        assert s["pe_total_oi"] == pe_oi
        assert s["ce_total_volume"] == ce_vol
        assert s["pe_total_volume"] == pe_vol
        assert s["pcr"] == round(pe_oi / ce_oi, 3)
        assert s["max_pain"] in [row["strike"] for row in payload["rows"]]
        pe_map = {row["strike"]: row["pe"]["open_interest"] for row in payload["rows"]}
        ce_map = {row["strike"]: row["ce"]["open_interest"] for row in payload["rows"]}
        best_loss, best_strike = None, None
        for cand in pe_map:
            loss = 0.0
            for s_strike, pe_oi_ in pe_map.items():
                if s_strike < cand:
                    loss += pe_oi_ * (cand - s_strike)
            for s_strike, ce_oi_ in ce_map.items():
                if s_strike > cand:
                    loss += ce_oi_ * (s_strike - cand)
            if best_loss is None or loss < best_loss:
                best_loss, best_strike = loss, cand
        assert s["max_pain"] == best_strike


def test_pcr_never_none_with_real_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        assert eng.chain()["summary"]["pcr"] is not None


def test_atm_ctx_helpers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = DemoChainEngine(_write_cfg(tmp, ["2026-01-29"]))
        ctx = eng.context()
        assert isinstance(ctx, AtmContext)
        assert ctx.strikes == tuple(range(48000, 49001, 100))
        assert ctx.spot == 48500 and ctx.atm == 48500


# --- entry point --------------------------------------------------------------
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
