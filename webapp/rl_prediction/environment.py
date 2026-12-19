"""Gymnasium paper-trading environment for the RL Prediction Agent.

Actions:
    0 = HOLD
    1 = LONG
    2 = SHORT

This environment is simulation-only. It never connects to a broker.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PaperTradingEnv(gym.Env):
    """Single-instrument, candle-by-candle paper-trading simulator."""

    metadata = {"render_modes": ["human"]}

    HOLD = 0
    LONG = 1
    SHORT = 2

    def __init__(
        self,
        candles,
        initial_balance=100000.0,
        position_fraction=0.25,
        transaction_cost=0.0005,
        slippage=0.0002,
        max_drawdown=0.20,
        drawdown_penalty=0.10,
        reward_scale=100.0,
        start_index=0,
    ):
        super().__init__()

        data = np.asarray(candles, dtype=np.float64)

        if data.ndim != 2 or data.shape[1] < 6:
            raise ValueError(
                "candles must be a 2D array with columns: "
                "open, high, low, close, volume, open_interest"
            )
        if len(data) < 3:
            raise ValueError("At least three candles are required.")
        if not isinstance(start_index, int) or not 0 <= start_index < len(data) - 1:
            raise ValueError("start_index must be an integer within the episode data.")
        if not np.isfinite(data[:, :6]).all():
            raise ValueError("Candle data contains NaN or infinite values.")
        if data.shape[1] >= 7:
            if not np.isfinite(data[:, 6]).all():
                raise ValueError("OI availability contains NaN or infinity.")
            if not np.isin(data[:, 6], [0.0, 1.0]).all():
                raise ValueError("OI availability must contain only 0 or 1.")

        if 8 <= data.shape[1] < 13:
            raise ValueError(
                "Index features require all 13 dataset columns."
            )

        self.has_index_features = data.shape[1] >= 13

        if self.has_index_features:
            if not np.isfinite(data[:, 7:13]).all():
                raise ValueError("Index features contain NaN or infinity.")

            if not np.isin(data[:, 11:13], [0.0, 1.0]).all():
                raise ValueError(
                    "Index availability flags must contain only 0 or 1."
                )

            if np.any(data[:, 10] < 0):
                raise ValueError("Index volume ratio cannot be negative.")
        if np.any(data[:, 3] <= 0):
            raise ValueError("Close prices must be positive.")
        if np.any(data[:, 1] < data[:, 2]):
            raise ValueError("Invalid candle: high is below low.")

        if initial_balance <= 0:
            raise ValueError("initial_balance must be positive.")
        if not 0 < position_fraction <= 1:
            raise ValueError("position_fraction must be in (0, 1].")
        if not 0 <= transaction_cost < 1 or not 0 <= slippage < 1:
            raise ValueError("Costs and slippage must be in [0, 1).")
        if not 0 < max_drawdown < 1:
            raise ValueError("max_drawdown must be in (0, 1).")

        self.data = data
        self.start_index = start_index
        self.initial_balance = float(initial_balance)
        self.position_fraction = float(position_fraction)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)
        self.max_drawdown = float(max_drawdown)
        self.drawdown_penalty = float(drawdown_penalty)
        self.reward_scale = float(reward_scale)

        # Legacy datasets use 14 observations.
        # Multimodal datasets add six BANKNIFTY index observations.
        observation_size = 20 if self.has_index_features else 14
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(observation_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        self.current_step = self.start_index
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0
        self.entry_price = None
        self.total_trades = 0
        self.total_costs = 0.0
        self.max_observed_drawdown = 0.0

    def _observation(self):
        row = self.data[self.current_step]
        start = max(0, self.current_step - 25)
        history = self.data[start:self.current_step + 1]
        closes = history[:, 3]

        def ema(values, period):
            if len(values) < period:
                return float(values[-1])
            alpha = 2.0 / (period + 1)
            result = float(np.mean(values[:period]))
            for value in values[period:]:
                result = alpha * float(value) + (1 - alpha) * result
            return result

        changes = np.diff(closes)
        recent = changes[-14:]
        gains = np.maximum(recent, 0).mean() if len(recent) else 0.0
        losses = np.maximum(-recent, 0).mean() if len(recent) else 0.0
        rsi = (
            100.0 if losses == 0 and gains > 0
            else 50.0 if losses == 0
            else 100.0 - 100.0 / (1.0 + gains / losses)
        )

        close = float(row[3])
        previous_close = (
            float(self.data[self.current_step - 1, 3])
            if self.current_step > 0 else close
        )
        volume_mean = max(float(np.mean(history[:, 4])), 1.0)
        oi_previous = (
            float(self.data[self.current_step - 1, 5])
            if self.current_step > 0 else float(row[5])
        )

        values = [
            float(row[0] / close - 1.0),
            float(row[1] / close - 1.0),
            float(row[2] / close - 1.0),
            float(row[4] / volume_mean - 1.0),
            float(row[5] / max(abs(oi_previous), 1.0) - 1.0),
            float(close / previous_close - 1.0),
            float(close / max(ema(closes, 12), 1e-9) - 1.0),
            float(close / max(ema(closes, 26), 1e-9) - 1.0),
            float((rsi - 50.0) / 50.0),
            float((row[1] - row[2]) / close),
            float((row[3] - row[0]) / close),
            float(self.position),
            float(self.equity / self.initial_balance - 1.0),
            float(row[6]) if self.data.shape[1] >= 7 else 1.0,
        ]

        if self.has_index_features:
            values.extend([
                float(row[7]) / 2.0,
                float(row[8]) / 2.0,
                float(row[9]) / 2.0,
                float(np.log1p(row[10])),
                float(row[11]),
                float(row[12]),
            ])

        observation = np.nan_to_num(
            np.asarray(values, dtype=np.float32),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        return np.clip(observation, -10.0, 10.0).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.start_index
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0
        self.entry_price = None
        self.total_trades = 0
        self.total_costs = 0.0
        self.max_observed_drawdown = 0.0

        return self._observation(), {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        if self.current_step >= len(self.data) - 1:
            raise RuntimeError("Episode is finished. Call reset().")

        current_close = float(self.data[self.current_step, 3])
        next_row = self.data[self.current_step + 1]
        next_open = float(next_row[0])
        next_close = float(next_row[3])

        desired = {
            self.HOLD: self.position,
            self.LONG: 1,
            self.SHORT: -1,
        }[int(action)]

        previous_equity = self.equity
        old_position = self.position

        # Existing position earns the close-to-next-open gap.
        gap_return = next_open / current_close - 1.0
        gap_pnl = (
            self.equity * self.position_fraction
            * old_position * gap_return
        )
        self.equity = max(0.0, self.equity + gap_pnl)

        # Execute the target position at the next candle open.
        turnover = abs(desired - old_position)
        trading_cost = (
            self.equity * self.position_fraction * turnover
            * (self.transaction_cost + self.slippage)
        )
        self.equity = max(0.0, self.equity - trading_cost)

        if turnover:
            self.total_trades += 1
            self.total_costs += trading_cost
            self.entry_price = next_open if desired else None

        self.position = desired

        # Target position earns the next open-to-close movement.
        intraday_return = next_close / next_open - 1.0
        intraday_pnl = (
            self.equity * self.position_fraction
            * self.position * intraday_return
        )
        self.equity = max(0.0, self.equity + intraday_pnl)

        self.current_step += 1

        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = (
            1.0 - self.equity / self.peak_equity
            if self.peak_equity else 0.0
        )
        self.max_observed_drawdown = max(
            self.max_observed_drawdown, drawdown
        )

        terminated_by_drawdown = (
            self.equity
            <= self.initial_balance * (1.0 - self.max_drawdown)
        )
        terminated = (
            self.current_step >= len(self.data) - 1
            or terminated_by_drawdown
        )

        # Close any remaining position at episode end.
        liquidation_cost = 0.0
        if terminated and self.position != 0:
            liquidation_cost = (
                self.equity * self.position_fraction
                * abs(self.position)
                * (self.transaction_cost + self.slippage)
            )
            self.equity = max(0.0, self.equity - liquidation_cost)
            self.total_costs += liquidation_cost
            self.total_trades += 1
            self.position = 0
            self.entry_price = None

        self.balance = self.equity
        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = (
            1.0 - self.equity / self.peak_equity
            if self.peak_equity else 0.0
        )
        self.max_observed_drawdown = max(
            self.max_observed_drawdown, drawdown
        )

        equity_return = (
            self.equity / previous_equity - 1.0
            if previous_equity else -1.0
        )
        penalty = self.drawdown_penalty * max(
            0.0, drawdown - self.max_drawdown * 0.5
        )
        reward = self.reward_scale * (equity_return - penalty)

        info = {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
            "gap_return_pct": gap_return * 100.0,
            "intraday_return_pct": intraday_return * 100.0,
            "gap_pnl": gap_pnl,
            "intraday_pnl": intraday_pnl,
            "trading_cost": trading_cost,
            "liquidation_cost": liquidation_cost,
            "reward": reward,
            "drawdown_pct": drawdown * 100.0,
            "total_trades": self.total_trades,
            "total_costs": self.total_costs,
            "terminated_by_drawdown": terminated_by_drawdown,
        }

        return (
            self._observation(),
            float(reward),
            terminated,
            False,
            info,
        )

    def render(self):
        print(
            f"Step={self.current_step} "
            f"Equity={self.equity:.2f} "
            f"Position={self.position} "
            f"Drawdown={self.max_observed_drawdown:.2%}"
        )
