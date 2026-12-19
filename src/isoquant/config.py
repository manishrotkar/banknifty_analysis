"""Configuration dataclasses and a strict JSON loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REQUIRED_KEYS = {
    "symbol", "kind", "exchange", "lot_size", "strike_step", "expiries"
}


class ConfigError(ValueError):
    """Raised when a configuration file has invalid values."""


@dataclass(frozen=True)
class SymbolConfig:
    """Static definition of one symbol in the market universe."""

    symbol: str
    kind: str
    exchange: str
    lot_size: int | None
    strike_step: int | None
    expiries: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration: a set of symbol definitions."""

    symbols: dict[str, SymbolConfig]

    def get(self, symbol: str) -> SymbolConfig:
        try:
            return self.symbols[symbol]
        except KeyError:
            raise KeyError(f"unknown symbol: {symbol!r}") from None


def _validate_symbol_entry(entry: Any, where: str) -> SymbolConfig:
    if not isinstance(entry, dict):
        raise ConfigError(
            f"{where}: expected an object, got {type(entry).__name__}"
        )

    missing = _REQUIRED_KEYS - entry.keys()
    if missing:
        raise ConfigError(f"{where}: missing keys: {sorted(missing)}")

    symbol = entry["symbol"]
    kind = entry["kind"]
    exchange = entry["exchange"]
    lot_size = entry["lot_size"]
    strike_step = entry["strike_step"]
    expiries = entry["expiries"]

    if not isinstance(symbol, str) or not symbol.strip():
        raise ConfigError(f"{where}.symbol: must be a non-empty string")

    if kind not in ("index", "stock"):
        raise ConfigError(
            f"{where}.kind: must be 'index' or 'stock', got {kind!r}"
        )

    if not isinstance(exchange, str) or not exchange.strip():
        raise ConfigError(f"{where}.exchange: must be a non-empty string")

    # Derivative metadata is mandatory for indices in this configuration.
    # For stocks, null explicitly means that verified metadata has not yet
    # been configured. It must not be treated as a usable contract value.
    for field_name, value in (
        ("lot_size", lot_size),
        ("strike_step", strike_step),
    ):
        if value is None and kind == "stock":
            continue
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ConfigError(
                f"{where}.{field_name}: must be a positive integer"
                + (" or null for a stock" if kind == "stock" else "")
            )

    if not isinstance(expiries, list) or not all(
        isinstance(expiry, str) and expiry.strip()
        for expiry in expiries
    ):
        raise ConfigError(
            f"{where}.expiries: must be a list of non-empty strings"
        )

    return SymbolConfig(
        symbol=symbol.strip(),
        kind=kind,
        exchange=exchange.strip(),
        lot_size=lot_size,
        strike_step=strike_step,
        expiries=list(expiries),
    )


def validate_config_payload(payload: Any) -> AppConfig:
    """Validate an already-parsed JSON payload and return an AppConfig."""

    if not isinstance(payload, dict):
        raise ConfigError("top level: expected a JSON object")
    if "symbols" not in payload:
        raise ConfigError("top level: missing key 'symbols'")

    raw_symbols = payload["symbols"]
    if not isinstance(raw_symbols, list):
        raise ConfigError("'symbols': must be a list")

    symbols: dict[str, SymbolConfig] = {}
    for index, entry in enumerate(raw_symbols):
        cfg = _validate_symbol_entry(entry, f"symbols[{index}]")
        if cfg.symbol in symbols:
            raise ConfigError(f"duplicate symbol: {cfg.symbol!r}")
        symbols[cfg.symbol] = cfg

    return AppConfig(symbols=symbols)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a configuration JSON file."""

    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"config file is not valid JSON: {path}: {exc}"
        ) from exc

    return validate_config_payload(payload)
