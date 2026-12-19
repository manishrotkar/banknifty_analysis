"""Tests for src/isoquant/symbol_master.py — stdlib only (run directly or via pytest)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isoquant.config import SymbolConfig  # noqa: E402
from isoquant.contracts import (  # noqa: E402
    OptionContract,
    OptionType,
    chain_for_strike,
    is_valid_strike,
)
from isoquant.symbol_master import SymbolMaster  # noqa: E402


def make_cfg(**overrides) -> SymbolConfig:
    base = dict(
        symbol="BANKNIFTY",
        kind="index",
        exchange="NSE",
        lot_size=15,
        strike_step=100,
        expiries=["2026-01-29"],
    )
    base.update(overrides)
    return SymbolConfig(**base)


# --- contracts.py -----------------------------------------------------------
def test_option_type_parse_and_errors() -> None:
    assert OptionType.parse("ce") is OptionType.CE
    assert OptionType.parse("PE") is OptionType.PE
    for bad in ("XX", "", "call"):
        try:
            OptionType.parse(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_contract_validation() -> None:
    assert OptionContract("BANKNIFTY", "2026-01-29", 50000, OptionType.CE).is_call
    assert OptionContract("BANKNIFTY", "2026-01-29", 50000, OptionType.PE).is_put
    for bad_args in (
        ("BANKNIFTY", "2026-01-29", 0, OptionType.CE),        # non-positive strike
        ("BANKNIFTY", "2026-01-29", 50000.0, OptionType.CE),  # float strike
        ("BANKNIFTY", "2026-01-29", 50000, "CE"),             # raw string not allowed
        ("", "2026-01-29", 50000, OptionType.CE),             # empty underlying
        ("BANKNIFTY", "", 50000, OptionType.CE),              # empty expiry
    ):
        try:
            OptionContract(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_args}")


def test_is_valid_strike() -> None:
    assert is_valid_strike(50000, 100)
    assert not is_valid_strike(50050, 100)
    assert not is_valid_strike(0, 100)
    assert not is_valid_strike(-50000, 100)
    assert not is_valid_strike(True, 100)
    assert not is_valid_strike(50000, 0)


def test_chain_for_strike_pair() -> None:
    call, put = chain_for_strike("BANKNIFTY", "2026-01-29", 50100)
    assert call.strike == put.strike == 50100
    assert call.option_type is OptionType.CE and put.option_type is OptionType.PE
    assert call.label() == "BANKNIFTY 2026-01-29 50100 CE"


# --- SymbolMaster -----------------------------------------------------------
def test_resolve_atm() -> None:
    master = SymbolMaster(make_cfg())
    assert master.resolve_atm(50000) == 50000
    assert master.resolve_atm(50049.99) == 50000
    assert master.resolve_atm(50050) == 50100      # tie -> round up
    assert master.resolve_atm(50149.99) == 50100
    assert master.resolve_atm(50051) == 50100      # just past the midpoint
    assert master.resolve_atm(50000.01) == 50000   # just above a strike
    try:
        master.resolve_atm(0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for spot=0")


def test_strike_range_and_membership() -> None:
    master = SymbolMaster(make_cfg())
    assert master.strikes == ()
    master.set_strike_range(49800, 50200)
    assert master.strikes == (49800, 49900, 50000, 50100, 50200)
    assert master.has_strike(50000)
    assert not master.has_strike(50050)          # valid multiple, off ladder
    assert not master.is_valid_strike(50050)     # invalid at config level too
    try:
        master.set_strike_range(50200, 49800)
    except ValueError as exc:
        assert "above" in str(exc)
    else:
        raise AssertionError("expected ValueError for inverted range")
    try:
        master.set_strike_range(49805, 50200)    # not a step multiple
    except ValueError as exc:
        assert "multiples of strike_step" in str(exc)
    else:
        raise AssertionError("expected ValueError for off-ladder bounds")


def test_nearest_strikes() -> None:
    master = SymbolMaster(make_cfg())
    master.set_strike_range(49700, 50300)
    assert master.nearest_strikes(50000, 1) == (50000,)
    assert master.nearest_strikes(50000, 3) == (50000, 49900, 50100)
    assert master.nearest_strikes(49700, 4) == (49700, 49800, 49900, 50000)  # no below-ATM strikes
    for bad in (0, -1):
        try:
            master.nearest_strikes(50000, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for count={bad}")
    try:
        master.nearest_strikes(50050, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for off-ladder ATM")


def test_build_chain() -> None:
    master = SymbolMaster(make_cfg())  # expiry 2026-01-29 configured
    master.set_strike_range(49800, 50200)
    chain = master.build_chain("2026-01-29", [50100, 49900, 50000])
    assert [c.strike for c in chain] == [49900, 49900, 50000, 50000, 50100, 50100]
    assert all(isinstance(c, OptionContract) for c in chain)
    assert [c.option_type.value for c in chain] == ["CE", "PE", "CE", "PE", "CE", "PE"]

    # unconfigured expiry
    try:
        master.build_chain("2026-02-26", [50000])
    except ValueError as exc:
        assert "not configured" in str(exc)
    else:
        raise AssertionError("expected ValueError for unconfigured expiry")

    # off-ladder strike
    try:
        master.build_chain("2026-01-29", [50050])
    except ValueError as exc:
        assert "not on the configured ladder" in str(exc)
    else:
        raise AssertionError("expected ValueError for off-ladder strike")

    # duplicates
    try:
        master.build_chain("2026-01-29", [50000, 50000])
    except ValueError as exc:
        assert "duplicates" in str(exc)
    else:
        raise AssertionError("expected ValueError for duplicate strikes")

    # empty
    try:
        master.build_chain("2026-01-29", [])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty strikes")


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
