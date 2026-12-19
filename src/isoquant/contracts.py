"""Immutable data contracts for option instruments.

Phase 1: pure data + pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OptionType(str, Enum):
    """Option side, per exchange convention."""

    CE = "CE"  # call
    PE = "PE"  # put

    @classmethod
    def parse(cls, raw: str) -> "OptionType":
        value = str(raw).strip().upper()
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"invalid option type: {raw!r} (expected 'CE' or 'PE')") from None


@dataclass(frozen=True)
class OptionContract:
    """One listed option contract. Hashable and comparable, never mutated."""

    underlying: str
    expiry: str  # convention: ISO 'YYYY-MM-DD' (format itself is not validated here)
    strike: int
    option_type: OptionType

    def __post_init__(self) -> None:
        if not isinstance(self.underlying, str) or not self.underlying.strip():
            raise ValueError("underlying must be a non-empty string")
        if not isinstance(self.expiry, str) or not self.expiry.strip():
            raise ValueError("expiry must be a non-empty string")
        if not isinstance(self.strike, int) or isinstance(self.strike, bool) or self.strike <= 0:
            raise ValueError("strike must be a positive integer")
        if not isinstance(self.option_type, OptionType):
            raise ValueError("option_type must be an OptionType")

    @property
    def is_call(self) -> bool:
        return self.option_type is OptionType.CE

    @property
    def is_put(self) -> bool:
        return self.option_type is OptionType.PE

    def label(self) -> str:
        return f"{self.underlying} {self.expiry} {self.strike} {self.option_type.value}"


def is_valid_strike(strike: int, step: int) -> bool:
    """True when strike is positive and an exact multiple of the strike step."""
    if not isinstance(strike, int) or isinstance(strike, bool) or strike <= 0:
        return False
    if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
        return False
    return strike % step == 0


def chain_for_strike(underlying: str, expiry: str, strike: int) -> tuple[OptionContract, OptionContract]:
    """The (CE, PE) pair for a single strike."""
    return (
        OptionContract(underlying=underlying, expiry=expiry, strike=strike, option_type=OptionType.CE),
        OptionContract(underlying=underlying, expiry=expiry, strike=strike, option_type=OptionType.PE),
    )
