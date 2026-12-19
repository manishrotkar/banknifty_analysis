"""Data models for the option-chain and strategy APIs (DEMO, in-memory).

Phase 1 scope: no database persistence. These models are plain dataclasses
that the strategy builder and views use. They contain no credentials and
no broker write operations — Fyers integration stays read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class StrategyLeg:
    """A single leg in a composable strategy."""
    side: str            # BUY or SELL
    option_type: str     # CE or PE
    strike: int
    expiry: str
    quantity: int


@dataclass
class StrategyDefinition:
    """A full strategy composed of legs."""
    name: str
    expiry: str
    legs: List[StrategyLeg] = field(default_factory=list)


@dataclass
class StrategyConfig:
    """Configuration for strategy analysis limits."""
    max_legs: int = 6
    min_quantity: int = 1
    allowed_sides: tuple = ("BUY", "SELL")
    allowed_option_types: tuple = ("CE", "PE")

# Register Django ORM models while preserving the strategy dataclasses above.
# Django discovers ORM models imported from this module.
from .persistence_models import (  # noqa: E402
    DataUpdateRun,
    HistoricalCandle,
    MarketInstrument,
    OptionChainSnapshot,
)
