"""Composable option-strategy analysis using deterministic demo prices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from chain.demo_data import DemoChainEngine
from chain.market_data import get_market_data
from chain.models import StrategyConfig, StrategyDefinition, StrategyLeg


class StrategyKind:
    BULL_CALL_SPREAD = "BULL_CALL_SPREAD"
    IRON_CONDOR = "IRON_CONDOR"
    COVERED_CALL = "COVERED_CALL"


@dataclass
class StrategyResult:
    legs: List[StrategyLeg]
    net_premium: float
    max_profit: Optional[float]
    max_loss: Optional[float]
    breakeven: Optional[float]
    breakevens: List[float]
    margin_estimate: Optional[float]
    data_source: str
    notes: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "legs": [self.leg_to_dict(leg) for leg in self.legs],
            "net_premium": self.net_premium,
            "max_profit": self.max_profit,
            "max_loss": self.max_loss,
            "breakeven": self.breakeven,
            "breakevens": self.breakevens,
            "margin_estimate": self.margin_estimate,
            "data_source": self.data_source,
            "notes": self.notes,
        }

    @staticmethod
    def leg_to_dict(leg: StrategyLeg) -> Dict[str, Any]:
        return {
            "side": leg.side,
            "option_type": leg.option_type,
            "strike": leg.strike,
            "expiry": leg.expiry,
            "quantity": leg.quantity,
        }


class StrategyBuilder:
    """Analyse option legs at expiry against the deterministic demo chain."""

    def __init__(
        self, engine: DemoChainEngine | None = None, config: StrategyConfig | None = None
    ) -> None:
        self._engine = engine
        self._config = config or StrategyConfig()

    def _chain(self, expiry: str | None) -> dict[str, Any]:
        if self._engine is not None:
            return self._engine.chain(expiry)
        return get_market_data().option_chain(expiry)

    def analyze(self, payload: Dict[str, Any]) -> StrategyResult:
        """Validate an API payload and return its deterministic demo analysis."""
        if not isinstance(payload, dict):
            raise ValueError("strategy payload must be an object")

        requested_expiry = payload.get("expiry")
        if requested_expiry is not None and (
            not isinstance(requested_expiry, str) or not requested_expiry
        ):
            raise ValueError("expiry must be a non-empty string when provided")
        chain_payload = self._chain(requested_expiry)
        expiry = chain_payload["expiry"]

        name = payload.get("name", "Unnamed")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        legs_raw = payload.get("legs")
        if not isinstance(legs_raw, list) or not legs_raw:
            raise ValueError("legs must be a non-empty list")

        legs: list[StrategyLeg] = []
        for index, raw_leg in enumerate(legs_raw, start=1):
            if not isinstance(raw_leg, dict):
                raise ValueError(f"leg {index} must be an object")
            side = raw_leg.get("side")
            option_type = raw_leg.get("option_type")
            strike = raw_leg.get("strike")
            quantity = raw_leg.get("quantity")
            leg_expiry = raw_leg.get("expiry", expiry)
            if side not in self._config.allowed_sides:
                raise ValueError(f"leg {index}: side must be BUY or SELL")
            if option_type not in self._config.allowed_option_types:
                raise ValueError(f"leg {index}: option_type must be CE or PE")
            if type(strike) is not int:
                raise ValueError(f"leg {index}: strike must be an integer")
            if type(quantity) is not int or quantity < self._config.min_quantity:
                raise ValueError(
                    f"leg {index}: quantity must be an integer of at least "
                    f"{self._config.min_quantity}"
                )
            if leg_expiry != expiry:
                raise ValueError(f"leg {index}: expiry must match strategy expiry {expiry!r}")
            legs.append(StrategyLeg(side, option_type, strike, expiry, quantity))

        definition = StrategyDefinition(name=name.strip(), expiry=expiry, legs=legs)
        return self._build_from_chain(definition, chain_payload)

    def build(self, definition: StrategyDefinition) -> StrategyResult:
        """Analyse an already validated strategy definition."""
        if not isinstance(definition, StrategyDefinition):
            raise ValueError("definition must be a StrategyDefinition")
        return self._build_from_chain(definition, self._chain(definition.expiry))

    def _build_from_chain(
        self, definition: StrategyDefinition, chain_payload: dict[str, Any]
    ) -> StrategyResult:
        self._validate_definition(definition)
        chain = {row["strike"]: row for row in chain_payload["rows"]}
        missing = sorted({leg.strike for leg in definition.legs} - chain.keys())
        if missing:
            raise ValueError(f"strikes not in ladder: {missing}")

        lot_size = chain_payload["lot_size"]
        net_premium = 0.0
        for leg in definition.legs:
            premium = chain[leg.strike][leg.option_type.lower()]["ltp"]
            direction = 1 if leg.side == "BUY" else -1
            net_premium += direction * premium * leg.quantity * lot_size
        return self._analyze(
            definition.legs,
            net_premium,
            lot_size,
            chain_payload["data_source"],
        )

    def _validate_definition(self, definition: StrategyDefinition) -> None:
        if not definition.legs:
            raise ValueError("legs must be a non-empty list")
        if len(definition.legs) > self._config.max_legs:
            raise ValueError(f"at most {self._config.max_legs} legs are supported")
        for index, leg in enumerate(definition.legs, start=1):
            if leg.side not in self._config.allowed_sides:
                raise ValueError(f"leg {index}: side must be BUY or SELL")
            if leg.option_type not in self._config.allowed_option_types:
                raise ValueError(f"leg {index}: option_type must be CE or PE")
            if type(leg.strike) is not int:
                raise ValueError(f"leg {index}: strike must be an integer")
            if type(leg.quantity) is not int or leg.quantity < self._config.min_quantity:
                raise ValueError(
                    f"leg {index}: quantity must be an integer of at least "
                    f"{self._config.min_quantity}"
                )
            if leg.expiry != definition.expiry:
                raise ValueError(f"leg {index}: expiry must match strategy expiry")

    def _analyze(
        self,
        legs: list[StrategyLeg],
        net_premium: float,
        lot_size: int,
        data_source: str,
    ) -> StrategyResult:
        strikes = sorted({leg.strike for leg in legs})
        points = [0, *strikes]
        pnl = [self._pnl_at_expiry(spot, legs, net_premium, lot_size) for spot in points]

        tail_slope = sum(
            (1 if leg.side == "BUY" else -1) * leg.quantity * lot_size
            for leg in legs
            if leg.option_type == "CE"
        )
        max_profit = None if tail_slope > 0 else max(0.0, max(pnl))
        max_loss = None if tail_slope < 0 else max(0.0, -min(pnl))
        breakevens = self._breakevens(points, pnl, tail_slope)
        margin_estimate = max_loss if max_loss is not None else None
        source_note = (
            "DEMO-only expiry payoff using synthetic option premiums."
            if data_source == "DEMO"
            else "Expiry payoff using a read-only live Fyers option-price snapshot."
        )
        notes = (
            f"{source_note} Amounts include the configured lot size; "
            "margin_estimate is a risk reserve for defined-risk positions, "
            "not broker margin."
        )
        if margin_estimate is None:
            notes += " Margin is unavailable because the payoff has unlimited downside."
        return StrategyResult(
            legs=legs,
            net_premium=round(net_premium, 2),
            max_profit=None if max_profit is None else round(max_profit, 2),
            max_loss=None if max_loss is None else round(max_loss, 2),
            breakeven=breakevens[0] if breakevens else None,
            breakevens=breakevens,
            margin_estimate=None if margin_estimate is None else round(margin_estimate, 2),
            data_source=data_source,
            notes=notes,
        )

    @staticmethod
    def _pnl_at_expiry(
        spot: float, legs: list[StrategyLeg], net_premium: float, lot_size: int
    ) -> float:
        intrinsic_value = 0.0
        for leg in legs:
            intrinsic = max(spot - leg.strike, 0.0) if leg.option_type == "CE" else max(
                leg.strike - spot, 0.0
            )
            direction = 1 if leg.side == "BUY" else -1
            intrinsic_value += direction * intrinsic * leg.quantity * lot_size
        return intrinsic_value - net_premium

    @staticmethod
    def _breakevens(points: list[int], pnl: list[float], tail_slope: int) -> list[float]:
        roots: list[float] = []

        def add(root: float) -> None:
            rounded = round(root, 2)
            if not roots or roots[-1] != rounded:
                roots.append(rounded)

        for index, value in enumerate(pnl):
            if abs(value) < 1e-9:
                add(points[index])
            if index and value * pnl[index - 1] < 0:
                left_spot, right_spot = points[index - 1], points[index]
                left_pnl = pnl[index - 1]
                add(left_spot + (right_spot - left_spot) * (-left_pnl) / (value - left_pnl))

        if tail_slope:
            root = points[-1] - pnl[-1] / tail_slope
            if root >= points[-1] and abs(pnl[-1]) >= 1e-9:
                add(root)
        return roots

    def evaluate_plugins(self, plugins: List[Callable]) -> List[str]:
        return []


# Backwards-compatible alias used by older imports.
StrategyBuilderService = StrategyBuilder
