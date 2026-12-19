
"""Thread-safe read-only market-data facade with DEMO fallback."""

from __future__ import annotations

import threading
from typing import Any

from .demo_data import DemoChainEngine
from .fyers_client import (
    DataSourceError,
    FyersReadOnlyClient,
    MAX_OPTION_CHAIN_STRIKE_COUNT,
    SYMBOL_MAP,
)


# Lot sizes are included only where configured and should be verified against
# the current exchange contract specifications before trading.
LOT_SIZES = {
    "BANKNIFTY": 15,
}

SUPPORTED_SYMBOLS = tuple(
    symbol for symbol in SYMBOL_MAP if symbol != "INDEX"
)


class MarketData:
    """Use Fyers live chains when valid; otherwise return DEMO data."""

    def __init__(self) -> None:
        self._demo = DemoChainEngine()
        self._fyers = FyersReadOnlyClient()
        self._lock = threading.Lock()
        self._source = "DEMO"
        self._last_live_error: str | None = None

    def refresh(self) -> None:
        with self._lock:
            self._demo.reload()
            self._fyers = FyersReadOnlyClient()
            self._source = "DEMO"
            self._last_live_error = None

    @property
    def source(self) -> str:
        return self._source

    @property
    def provider_status(self) -> dict[str, Any]:
        return {
            "provider": "fyers",
            "configured": self._fyers.available,
            "active_source": self._source,
            "reason": self._last_live_error or self._fyers.status.reason,
        }

    def option_chain(
        self,
        expiry: str | None = None,
        symbol: str = "BANKNIFTY",
    ) -> dict[str, Any]:
        """Return an option chain for a configured underlying symbol."""
        selected_symbol = (symbol or "BANKNIFTY").strip().upper()

        if selected_symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(
                f"Unsupported symbol {selected_symbol!r}. "
                f"Supported symbols: {', '.join(SUPPORTED_SYMBOLS)}"
            )

        with self._lock:
            if self._fyers.available:
                try:
                    payload = self._live_chain(selected_symbol, expiry)
                except (DataSourceError, ValueError) as exc:
                    self._source = "DEMO"
                    self._last_live_error = str(exc)

                    # Do not silently present BANKNIFTY demo data as a stock
                    # option chain when live data for that stock fails.
                    if selected_symbol != "BANKNIFTY":
                        raise DataSourceError(
                            f"Live option-chain data for {selected_symbol} "
                            f"is unavailable: {type(exc).__name__}: {exc}"
                        ) from exc
                else:
                    self._source = "LIVE"
                    self._last_live_error = None
                    return payload

            if selected_symbol != "BANKNIFTY":
                raise DataSourceError(
                    f"Live option-chain data for {selected_symbol} is unavailable "
                    "and demo data is only configured for BANKNIFTY."
                )

            payload = self._demo.chain(expiry)
            payload["symbol"] = selected_symbol
            payload["data_source"] = "DEMO"
            payload["supported_symbols"] = list(SUPPORTED_SYMBOLS)
            return payload

    def _live_chain(
        self,
        symbol: str,
        expiry: str | None,
    ) -> dict[str, Any]:
        provider_symbol = SYMBOL_MAP[symbol]

        # First request obtains the provider's available expiry list.
        first = self._fyers.option_chain(
            symbol=provider_symbol,
            strike_count=MAX_OPTION_CHAIN_STRIKE_COUNT,
        )
        data = self._chain_data(first)
        expiry_data = data.get("expiryData") or []
        selected = self._select_expiry(expiry_data, expiry)

        # Fetch the selected expiry explicitly when one was requested.
        if expiry is not None:
            response = self._fyers.option_chain(
                symbol=provider_symbol,
                timestamp=str(selected["expiry"]),
                strike_count=MAX_OPTION_CHAIN_STRIKE_COUNT,
            )
            data = self._chain_data(response)
            # Some responses may omit expiryData on an expiry-specific request.
            returned_expiries = data.get("expiryData") or []
            if returned_expiries:
                selected = self._select_expiry(returned_expiries, expiry)

        return self._normalise_live_chain(data, selected, symbol)

    @staticmethod
    def _chain_data(response: dict[str, Any]) -> dict[str, Any]:
        data = response.get("data")
        if not isinstance(data, dict):
            raise DataSourceError(
                "Fyers option-chain response did not include market data"
            )
        return data

    @staticmethod
    def _select_expiry(
        expiries: list[Any],
        requested: str | None,
    ) -> dict[str, Any]:
        valid = [
            item for item in expiries
            if isinstance(item, dict) and item.get("expiry")
        ]
        if not valid:
            raise DataSourceError(
                "Fyers option-chain response did not include expiries"
            )

        if requested is None:
            return valid[0]

        for item in valid:
            if requested in {
                str(item.get("date", "")),
                str(item.get("expiry", "")),
            }:
                return item

        available = ", ".join(
            str(item.get("date", item["expiry"])) for item in valid
        )
        raise ValueError(
            f"expiry {requested!r} is not available from Fyers ({available})"
        )

    @classmethod
    def _normalise_live_chain(
        cls,
        data: dict[str, Any],
        selected_expiry: dict[str, Any],
        symbol: str = "BANKNIFTY",
    ) -> dict[str, Any]:
        options = data.get("optionsChain")
        if not isinstance(options, list):
            raise DataSourceError(
                "Fyers option-chain response did not include option contracts"
            )

        spot = 0.0
        by_strike: dict[int, dict[str, dict[str, Any]]] = {}

        for contract in options:
            if not isinstance(contract, dict):
                continue

            side = str(contract.get("option_type") or "").upper()
            if not side:
                spot = cls._number(contract.get("ltp"), spot)
                continue

            if side not in {"CE", "PE"}:
                continue

            strike = cls._integer(contract.get("strike_price"))
            if strike is None or strike <= 0:
                continue

            by_strike.setdefault(strike, {})[side] = cls._contract(
                contract, side
            )

        # Keep only strikes with both call and put records so totals and
        # max-pain calculations use a consistent set of strikes.
        rows = [
            {"strike": strike, "ce": pair["CE"], "pe": pair["PE"]}
            for strike, pair in sorted(by_strike.items())
            if "CE" in pair and "PE" in pair
        ]

        if not rows:
            raise DataSourceError(
                "Fyers option-chain response did not contain complete CE/PE pairs"
            )

        if spot <= 0:
            spot = cls._number(data.get("underlyingValue"))

        if spot <= 0:
            raise DataSourceError(
                "Fyers option-chain response did not include a valid underlying price"
            )

        atm = min(
            (row["strike"] for row in rows),
            key=lambda strike: (abs(strike - spot), -strike),
        )

        # Contract-level OI totals are retained for strike-level analysis.
        ce_oi = sum(row["ce"]["open_interest"] for row in rows)
        pe_oi = sum(row["pe"]["open_interest"] for row in rows)
        ce_volume = sum(row["ce"]["volume"] for row in rows)
        pe_volume = sum(row["pe"]["volume"] for row in rows)

        # Keep contract PCR separately from the provider's aggregate PCR.
        contract_pcr = pe_oi / ce_oi if ce_oi > 0 else None

        # Fyers aggregate OI is the preferred source for overall PCR.
        aggregate_call_oi = cls._integer(data.get("callOi"))
        aggregate_put_oi = cls._integer(data.get("putOi"))

        if (
            aggregate_call_oi is not None
            and aggregate_put_oi is not None
            and aggregate_call_oi > 0
            and aggregate_put_oi >= 0
        ):
            pcr = aggregate_put_oi / aggregate_call_oi
            pcr_source = "FYERS_AGGREGATE"
        else:
            pcr = contract_pcr
            pcr_source = "CONTRACT_FALLBACK"

        for row in rows:
            row["is_atm"] = row["strike"] == atm

        expiries = data.get("expiryData") or []
        expiry_labels = [
            str(item.get("date", item["expiry"]))
            for item in expiries
            if isinstance(item, dict) and item.get("expiry")
        ]

        return {
            "symbol": symbol,
            "exchange": "NSE",
            "lot_size": LOT_SIZES.get(symbol),
            "strike_step": cls._strike_step(rows),
            "expiries": expiry_labels,
            "expiry": str(
                selected_expiry.get("date", selected_expiry["expiry"])
            ),
            "is_demo_expiry": False,
            "data_source": "LIVE",
            "note": (
                "Read-only live Fyers option-chain data. "
                "Strike coverage is limited to the contracts returned by Fyers."
            ),
            "spot": spot,
            "atm": atm,
            "rows": rows,
            "strike_pairs_returned": len(rows),
            "summary": {
                "max_pain": cls._max_pain(rows),
                "pcr": round(pcr, 4) if pcr is not None else None,
                "contract_pcr": (
                    round(contract_pcr, 4)
                    if contract_pcr is not None else None
                ),
                "pcr_source": pcr_source,
                "aggregate_call_oi": aggregate_call_oi,
                "aggregate_put_oi": aggregate_put_oi,
                "ce_total_oi": ce_oi,
                "pe_total_oi": pe_oi,
                "ce_total_volume": ce_volume,
                "pe_total_volume": pe_volume,
                "atm_strike": atm,
            },
        }

    @classmethod
    def _contract(
        cls,
        raw: dict[str, Any],
        side: str,
    ) -> dict[str, Any]:
        greeks = (
            raw.get("greeks")
            if isinstance(raw.get("greeks"), dict)
            else {}
        )
        return {
            "side": side,
            "ltp": cls._number(raw.get("ltp")),
            "volume": cls._integer(raw.get("volume")) or 0,
            "open_interest": cls._integer(raw.get("oi")) or 0,
            "change_in_oi": cls._integer(raw.get("oich")) or 0,
            "iv": cls._number(greeks.get("iv")),
            "delta": cls._number(greeks.get("delta")),
            "gamma": cls._number(greeks.get("gamma")),
            "theta": cls._number(greeks.get("theta")),
            "vega": cls._number(greeks.get("vega")),
        }

    @staticmethod
    def _number(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _integer(value: Any) -> int | None:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _strike_step(rows: list[dict[str, Any]]) -> int:
        strikes = [row["strike"] for row in rows]
        gaps = [
            right - left
            for left, right in zip(strikes, strikes[1:])
            if right > left
        ]
        return min(gaps) if gaps else 0

    @staticmethod
    def _max_pain(rows: list[dict[str, Any]]) -> int:
        best_strike = rows[0]["strike"]
        best_loss: int | None = None

        for candidate in (row["strike"] for row in rows):
            loss = sum(
                row["pe"]["open_interest"]
                * max(candidate - row["strike"], 0)
                + row["ce"]["open_interest"]
                * max(row["strike"] - candidate, 0)
                for row in rows
            )
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_strike = candidate

        return best_strike


_MARKET_DATA: MarketData | None = None
_LOCK = threading.Lock()


def get_market_data() -> MarketData:
    global _MARKET_DATA
    with _LOCK:
        if _MARKET_DATA is None:
            _MARKET_DATA = MarketData()
        return _MARKET_DATA
