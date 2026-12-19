"""Risk-aware reward calculation for options-aware PPO."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RewardResult:
    reward: float
    equity_return: float
    drawdown: float
    drawdown_penalty: float


class OptionsAwareReward:
    """Calculate reward from realized portfolio equity.

    Transaction costs and slippage must already be deducted from equity.
    No additional trade-frequency or churn penalty is applied.
    """

    VERSION = "1.0"

    def __init__(
        self,
        max_drawdown=0.20,
        drawdown_penalty=0.10,
        reward_scale=100.0,
    ):
        if not 0 < max_drawdown < 1:
            raise ValueError("max_drawdown must be between 0 and 1.")

        if drawdown_penalty < 0:
            raise ValueError("drawdown_penalty cannot be negative.")

        if reward_scale <= 0:
            raise ValueError("reward_scale must be positive.")

        self.max_drawdown = float(max_drawdown)
        self.drawdown_penalty = float(drawdown_penalty)
        self.reward_scale = float(reward_scale)

    @staticmethod
    def _validate_finite(name, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        return value

    def calculate(
        self,
        previous_equity,
        current_equity,
        peak_equity,
    ):
        previous_equity = self._validate_finite(
            "previous_equity", previous_equity
        )
        current_equity = self._validate_finite(
            "current_equity", current_equity
        )
        peak_equity = self._validate_finite(
            "peak_equity", peak_equity
        )

        if previous_equity <= 0:
            raise ValueError("previous_equity must be positive.")

        if current_equity < 0:
            raise ValueError("current_equity cannot be negative.")

        if peak_equity <= 0:
            raise ValueError("peak_equity must be positive.")

        drawdown = max(
            0.0,
            1.0 - current_equity / peak_equity,
        )

        equity_return = current_equity / previous_equity - 1.0

        penalty = self.drawdown_penalty * max(
            0.0,
            drawdown - self.max_drawdown * 0.5,
        )

        reward = self.reward_scale * (equity_return - penalty)

        return RewardResult(
            reward=float(reward),
            equity_return=float(equity_return),
            drawdown=float(drawdown),
            drawdown_penalty=float(penalty),
        )

    def get_state(self):
        return {
            "version": self.VERSION,
            "max_drawdown": self.max_drawdown,
            "drawdown_penalty": self.drawdown_penalty,
            "reward_scale": self.reward_scale,
        }

    @classmethod
    def from_state(cls, state):
        if state.get("version") != cls.VERSION:
            raise ValueError("Unsupported reward-function version.")

        return cls(
            max_drawdown=state["max_drawdown"],
            drawdown_penalty=state["drawdown_penalty"],
            reward_scale=state["reward_scale"],
        )
