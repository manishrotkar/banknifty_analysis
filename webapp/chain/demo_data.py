"""Demo market-data engine for the BANKNIFTY option-chain API.

DEMO DATA ONLY. Every number produced by this module is synthetic and
derived deterministically from simple formulas. Nothing here comes from
a broker, exchange, or live feed. All values must be displayed in the
frontend with a DEMO label.

The strike ladder / ATM logic reuses the existing Phase 1 core package
`isoquant.symbol_master` so the same rules apply end to end.

Every payload marks the demo expiry with ``is_demo_expiry: true`` and a
human-readable ``note`` stating the expiry is synthetic. Callers must
surface this in the UI — never present a demo expiry as real market
metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from isoquant.config import ConfigError, load_config, validate_config_payload
from isoquant.symbol_master import SymbolMaster

# --- fallback demo config (used when configs/symbols.json is missing) ---
FALLBACK_SYMBOLS = {
    "symbols": [
        {
            "symbol": "BANKNIFTY",
            "kind": "index",
            "exchange": "NSE",
            "lot_size": 15,
            "strike_step": 100,
            "expiries": [
                "2025-01-30",
                "2025-02-27",
                "2025-03-27",
            ],
        }
    ]
}

# Deterministic pseudo-random seed so the same request always returns the
# same numbers (stable UI, stable tests).
_SEED = 20240130

# Fixed tenors (years). Purely synthetic, no real market meaning.
DEMO_TTM_NEAR = 0.02
DEMO_TTM_FAR = 0.06

# Number of strikes on each side of the ATM.
_LADDER_HALF = 5

# Synthetic fallback label used as the `expiry` field when no expiry is
# configured. This is NOT a real expiry and is never accepted as one
# when explicitly requested.
DEMO_EXPIRY_LABEL = "DEMO"


def _demo_rand(n: int) -> float:
    """Deterministic pseudo-random float in [0, 1) from an integer key."""
    x = math.sin(n * 12.9898 + 78.233 + _SEED) * 43758.5453
    return x - math.floor(x)


@dataclass(frozen=True)
class AtmContext:
    """Strike ladder around a demo spot price."""

    spot: int
    atm: int
    strikes: tuple[int, ...]  # 11 strikes centred on the ATM


class DemoChainEngine:
    """Builds the full API payloads from demo numbers."""

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = config_path
        self._load()

    def _load(self) -> None:
        path = self.config_path
        if path is None:
            from django.conf import settings

            path = str(settings.SYMBOLS_CONFIG_PATH)
        try:
            cfg = load_config(path)
        except (ConfigError, FileNotFoundError):
            cfg = validate_config_payload(FALLBACK_SYMBOLS)
            self.demo_mode = True  # config file missing/unusable
        else:
            self.demo_mode = False

        self._app = cfg
        self.symbol = "BANKNIFTY"
        sym = cfg.get(self.symbol)
        self._master = SymbolMaster(sym)
        self.strike_step = sym.strike_step
        self.lot_size = sym.lot_size
        self.exchange = sym.exchange
        self.expiries = list(sym.expiries)
        self._refresh_context()

    def _refresh_context(self) -> None:
        """Rebuild the strike ladder centred on the demo ATM.

        The ladder is atm-5*step ... atm ... atm+5*step, i.e. exactly
        2*_LADDER_HALF + 1 = 11 strikes, and the ATM is always included.
        The ATM is resolved once at load time and reused, guaranteeing the
        ladder is symmetric and deterministic across reloads.
        """
        step = self.strike_step
        spot = self._demo_spot()
        self._atm = self._master.resolve_atm(float(spot))
        self._strikes = tuple(
            self._atm + i * step for i in range(-_LADDER_HALF, _LADDER_HALF + 1)
        )
        self._ctx = AtmContext(spot=spot, atm=self._atm, strikes=self._strikes)

    def reload(self) -> None:
        self._load()

    # -- strike book -------------------------------------------------------
    def _demo_spot(self) -> int:
        # A plausible-looking demo level; NOT a live index value.
        return 48500

    def context(self) -> AtmContext:
        return self._ctx

    # -- per-contract numbers ---------------------------------------------
    def _ttm(self, expiry: str) -> float:
        """Safe demo time-to-expiry: never index into an empty list."""
        if not self.expiries:
            return DEMO_TTM_FAR
        try:
            return DEMO_TTM_NEAR if expiry == self.expiries[0] else DEMO_TTM_FAR
        except (TypeError, ValueError):
            return DEMO_TTM_FAR

    def _contract(
        self, strike: int, side: str, expiry: str, ctx: AtmContext
    ) -> dict[str, Any]:
        dist = strike - ctx.atm
        side_key = 0 if side == "CE" else 1
        moneyness = (1 if side == "CE" else -1) * dist  # >0 means ITM

        base_ltp = 250.0 + abs(dist) * 0.55
        if moneyness < 0:
            base_ltp += abs(moneyness) * 0.12
        ltp = round(base_ltp * (0.85 + 0.3 * _demo_rand(strike * 7 + side_key)), 2)

        oi = int(400_000 + 1_600_000 * _demo_rand(strike * 29 + 11 + side_key * 2))
        delta_change = _demo_rand(strike * 31 + 3 + side_key)
        oi_change = int((delta_change - 0.45) * 900_000)
        volume = int(
            (150_000 + 850_000 * _demo_rand(strike * 13 + 5 + side_key))
            * (0.25 + _demo_rand(strike * 41))
        )
        iv = round(12.5 + 9.0 * _demo_rand(strike * 53 + 4 + side_key), 2)

        ttm = self._ttm(expiry)
        if side == "CE":
            delta = 0.5 + 0.45 * math.tanh(dist / (2.0 * self.strike_step))
        else:
            delta = -0.5 + 0.45 * math.tanh(dist / (2.0 * self.strike_step))
        gamma = max(0.0, 0.0009 * (1 - abs(dist) / (6 * self.strike_step)))
        gamma_rounded = round(gamma, 5)
        # At the ATM (dist==0) add a small constant so the far tenor still
        # bleeds faster than the near one.
        theta = round(
            -3.0 - 0.6 * ttm * 10 - 6.0 * abs(dist) / (6 * self.strike_step) * ttm * 10,
            2,
        )
        vega = round(max(0.5, 6.0 * (1 - abs(dist) / (8 * self.strike_step))), 2)
        return {
            "strike": strike,
            "side": side,
            "ltp": float(ltp),
            "volume": volume,
            "open_interest": oi,
            "change_in_oi": oi_change,
            "iv": float(iv),
            "delta": round(delta, 3),
            "gamma": float(gamma_rounded),
            "theta": float(theta),
            "vega": float(vega),
        }

    def chain(self, expiry: str | None = None) -> dict[str, Any]:
        """Build the demo chain payload.

        When ``expiry`` is None the first configured expiry is used, falling
        back to the synthetic DEMO_EXPIRY_LABEL only when the configured list
        is EMPTY. Any explicitly requested expiry that is NOT in the
        configured list is rejected with ValueError — including when the
        configured list is empty, and including the synthetic label itself
        (which is never a real expiry and cannot be requested).
        """
        ctx = self.context()
        use_synthetic_default = expiry is None and not self.expiries
        if expiry is None:
            expiry = self.expiries[0] if self.expiries else DEMO_EXPIRY_LABEL
        if not self.expiries:
            # Only an omitted expiry may use the synthetic label.
            if not use_synthetic_default:
                raise ValueError(
                    f"expiry {expiry!r} is not in the configured demo list "
                    f"(no expiry configured; use /api/option-chain/ without ?expiry=)"
                )
        elif expiry not in self.expiries:
            raise ValueError(
                f"expiry {expiry!r} is not in the configured demo list "
                f"({', '.join(self.expiries)})"
            )

        rows: list[dict[str, Any]] = []
        ce_oi_total = 0
        pe_oi_total = 0
        ce_vol_total = 0
        pe_vol_total = 0
        pe_oi_map: dict[int, int] = {}
        ce_oi_map: dict[int, int] = {}
        for strike in ctx.strikes:
            ce = self._contract(strike, "CE", expiry, ctx)
            pe = self._contract(strike, "PE", expiry, ctx)
            pe_oi_map[strike] = pe["open_interest"]
            ce_oi_map[strike] = ce["open_interest"]
            ce_oi_total += ce["open_interest"]
            pe_oi_total += pe["open_interest"]
            ce_vol_total += ce["volume"]
            pe_vol_total += pe["volume"]
            rows.append({
                "strike": strike,
                "is_atm": strike == ctx.atm,
                "ce": {k: v for k, v in ce.items() if k != "strike"},
                "pe": {k: v for k, v in pe.items() if k != "strike"},
            })

        # Max pain: the strike minimising total writer payout.
        max_pain = None
        best = None
        for candidate in ctx.strikes:
            loss = 0.0
            for s in ctx.strikes:
                if s < candidate:
                    loss += pe_oi_map[s] * (candidate - s)
                if s > candidate:
                    loss += ce_oi_map[s] * (s - candidate)
            if best is None or loss < best:
                best = loss
                max_pain = candidate

        pcr = round(pe_oi_total / ce_oi_total, 3) if ce_oi_total else None
        return {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "lot_size": self.lot_size,
            "strike_step": self.strike_step,
            "expiries": list(self.expiries),
            "expiry": expiry,
            "is_demo_expiry": True,
            "data_source": "DEMO",
            "note": (
                "Demo data only. 'expiry' is a synthetic placeholder, "
                "NOT real market metadata."
            ),
            "spot": ctx.spot,
            "atm": ctx.atm,
            "rows": rows,
            "summary": {
                "max_pain": max_pain,
                "pcr": pcr,
                "ce_total_oi": ce_oi_total,
                "pe_total_oi": pe_oi_total,
                "ce_total_volume": ce_vol_total,
                "pe_total_volume": pe_vol_total,
                "atm_strike": ctx.atm,
            },
        }
