"""In-memory symbol master: strike ladders, ATM resolution, chain building.

Phase 1: pure computation only — no network, no broker, no database.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Iterable, Literal

from .config import SymbolConfig
from .contracts import OptionContract, OptionType, chain_for_strike, is_valid_strike

Side = Literal["CE", "PE"]


class SymbolMaster:
    """Strike/contract book for a single symbol, driven by its config."""

    def __init__(self, cfg: SymbolConfig):
        self.cfg = cfg
        self._step = cfg.strike_step
        self._lower: int | None = None
        self._upper: int | None = None
        self._strikes: list[int] = []
        self._rebuild()

    # -- ladder definition -------------------------------------------------
    def _rebuild(self) -> None:
        self._strikes = self._build_ladder(self._lower, self._upper)

    def _build_ladder(self, lower: int | None, upper: int | None) -> list[int]:
        step = self._step
        if lower is None and upper is None:
            return []
        if lower is not None and upper is None:
            upper = lower
        if lower is None:
            lower = upper
        if lower > upper:
            raise ValueError(f"lower strike {lower} is above upper strike {upper}")
        if lower % step != 0 or upper % step != 0:
            raise ValueError(f"strike bounds must be multiples of strike_step={step}")
        return list(range(lower, upper + 1, step))

    def set_strike_range(self, lower: int, upper: int) -> None:
        """Define the full strike ladder between two step-multiple bounds."""
        self._lower, self._upper = lower, upper
        self._rebuild()

    # -- queries -----------------------------------------------------------
    @property
    def strikes(self) -> tuple[int, ...]:
        """Available strikes, ascending."""
        return tuple(self._strikes)

    def is_valid_strike(self, strike: int) -> bool:
        """Config validity only (multiple of step); does not require ladder membership."""
        return is_valid_strike(strike, self._step)

    def has_strike(self, strike: int) -> bool:
        """True when the strike is on the configured ladder."""
        return self.is_valid_strike(strike) and strike in self._strikes

    def resolve_atm(self, spot: float) -> int:
        """Nearest valid step-multiple strike to the spot price.

        Ties round up (standard market convention for midpoint distances).
        """
        step = self._step
        if not spot > 0:
            raise ValueError(f"spot must be positive, got {spot!r}")
        base = int(spot // step) * step
        rem = spot - base
        strike = base + (step if rem * 2 >= step else 0)
        if self._strikes and strike not in self._strikes:
            raise ValueError(f"resolved ATM strike {strike} is not on the configured ladder")
        return strike

    def nearest_strikes(self, atm: int, count: int) -> tuple[int, ...]:
        """The `count` ladder strikes closest to `atm`, ordered by distance."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if not self.has_strike(atm):
            raise ValueError(f"atm strike {atm} is not on the configured ladder")
        ranked = sorted(self._strikes, key=lambda s: (abs(s - atm), s))
        return tuple(ranked[:count])

    def build_chain(self, expiry: str, strikes: Iterable[int]) -> tuple[OptionContract, ...]:
        """Contract pairs (CE before PE) for the given strikes, in strike order.

        Raises ValueError if any strike is invalid or off the ladder, or if
        duplicates are supplied.
        """
        req = list(strikes)
        if not req:
            raise ValueError("strikes: at least one strike is required")
        if len(set(req)) != len(req):
            raise ValueError("strikes: duplicates are not allowed")
        for s in req:
            if not self.has_strike(s):
                raise ValueError(f"strike {s} is not on the configured ladder")
        if expiry not in self.cfg.expiries:
            raise ValueError(
                f"expiry {expiry!r} is not configured; available: {self.cfg.expiries or '(none)'}"
            )
        contracts: list[OptionContract] = []
        for s in sorted(req):
            call, put = chain_for_strike(self.cfg.symbol, expiry, s)
            contracts.extend((call, put))
        return tuple(contracts)
