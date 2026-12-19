"""Options-aware PPO paper-trading environment.

This environment is independent of the existing futures-only baseline.
It accepts preprocessed observations while retaining raw futures OHLC data
for execution and portfolio accounting.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_prediction.options_aware.reward_function import OptionsAwareReward


class OptionsAwareTradingEnv(gym.Env):
    """Contract-isolated paper-trading environment for options-aware PPO.

    Actions:
        0 = HOLD
        1 = LONG
        2 = SHORT

    The observation at candle t is used to choose an action. The position
    change is executed at candle t+1 open, never at candle t close.
    """

    metadata = {"render_modes": ["human"]}

    HOLD = 0
    LONG = 1
    SHORT = 2

    def __init__(
        self,
        futures_candles,
        processed_features,
        initial_balance=100_000.0,
        position_fraction=0.25,
        transaction_cost=0.0005,
        slippage=0.0002,
        max_drawdown=0.20,
        drawdown_penalty=0.10,
        reward_scale=100.0,
        start_index=0,
    ):
        super().__init__()

        self.futures = np.asarray(futures_candles, dtype=np.float64)
        self.features = np.asarray(processed_features, dtype=np.float32)

        if self.futures.ndim != 2 or self.futures.shape[1] < 7:
            raise ValueError(
                "futures_candles must be a 2D array with at least "
                "7 columns: OHLCV, OI and OI availability."
            )

        if self.features.ndim != 2:
            raise ValueError("processed_features must be a 2D array.")

        if len(self.futures) != len(self.features):
            raise ValueError(
                "Futures candles and processed features must have "
                "the same number of rows."
            )

        if len(self.futures) < 3:
            raise ValueError("At least 3 candles are required.")

        if not np.isfinite(self.futures).all():
            raise ValueError("Futures candles contain non-finite values.")

        if not np.isfinite(self.features).all():
            raise ValueError("Processed features contain non-finite values.")

        if np.any(self.futures[:, 3] <= 0):
            raise ValueError("Futures close prices must be positive.")

        if np.any(self.futures[:, 0] <= 0):
            raise ValueError("Futures open prices must be positive.")

        if initial_balance <= 0:
            raise ValueError("initial_balance must be positive.")

        if not 0 < position_fraction <= 1:
            raise ValueError("position_fraction must be in (0, 1].")

        if transaction_cost < 0 or slippage < 0:
            raise ValueError("Transaction cost and slippage cannot be negative.")

        if not 0 < max_drawdown < 1:
            raise ValueError("max_drawdown must be in (0, 1).")

        if reward_scale <= 0:
            raise ValueError("reward_scale must be positive.")

        if not 0 <= start_index < len(self.futures) - 2:
            raise ValueError("start_index leaves insufficient candles.")

        self.initial_balance = float(initial_balance)
        self.position_fraction = float(position_fraction)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)
        self.max_drawdown = float(max_drawdown)
        self.drawdown_penalty = float(drawdown_penalty)
        self.reward_scale = float(reward_scale)
        self.start_index = int(start_index)

        self.reward_function = OptionsAwareReward(
            max_drawdown=self.max_drawdown,
            drawdown_penalty=self.drawdown_penalty,
            reward_scale=self.reward_scale,
        )

        self.market_feature_count = self.features.shape[1]
        self.state_feature_count = 5
        observation_size = (
            self.market_feature_count + self.state_feature_count
        )

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self._reset_portfolio()

    def _reset_portfolio(self):
        self.current_step = self.start_index
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0
        self.entry_price = None
        self.bars_held = 0
        self.total_trades = 0
        self.total_costs = 0.0
        self.max_observed_drawdown = 0.0
        self._episode_done = False

    def _observation(self):
        market = self.features[self.current_step]

        drawdown = (
            1.0 - self.equity / self.peak_equity
            if self.peak_equity > 0
            else 0.0
        )

        portfolio_state = np.asarray(
            [
                float(self.position),
                self.equity / self.initial_balance,
                drawdown,
                min(self.bars_held, 10_000) / 10_000.0,
                self.total_trades / max(1, self.current_step + 1),
            ],
            dtype=np.float32,
        )

        observation = np.concatenate(
            [market, portfolio_state]
        ).astype(np.float32)

        if not np.isfinite(observation).all():
            raise ValueError("Environment produced a non-finite observation.")

        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_portfolio()
        return self._observation(), {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
        }

    def step(self, action):
        if self._episode_done:
            raise RuntimeError(
                "Episode has ended. Call reset() before another step."
            )

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        if self.current_step >= len(self.futures) - 1:
            raise RuntimeError("No next candle is available for execution.")

        previous_equity = self.equity

        current_close = float(self.futures[self.current_step, 3])
        next_open = float(self.futures[self.current_step + 1, 0])
        next_close = float(self.futures[self.current_step + 1, 3])

        if next_open <= 0 or next_close <= 0:
            raise ValueError("Execution prices must be positive.")

        gap_return = next_open / current_close - 1.0
        gap_pnl = (
            self.equity
            * self.position_fraction
            * self.position
            * gap_return
        )
        self.equity = max(0.0, self.equity + gap_pnl)

        target_position = {
            self.HOLD: self.position,
            self.LONG: 1,
            self.SHORT: -1,
        }[int(action)]

        trading_cost = 0.0
        position_changed = target_position != self.position

        if position_changed:
            turnover = abs(target_position - self.position)
            trading_cost = (
                self.equity
                * self.position_fraction
                * turnover
                * (self.transaction_cost + self.slippage)
            )
            self.equity = max(0.0, self.equity - trading_cost)
            self.total_costs += trading_cost
            self.total_trades += 1

            self.position = target_position
            self.entry_price = next_open if target_position != 0 else None
            self.bars_held = 0

        intraday_return = next_close / next_open - 1.0
        intraday_pnl = (
            self.equity
            * self.position_fraction
            * self.position
            * intraday_return
        )
        self.equity = max(0.0, self.equity + intraday_pnl)

        if self.position != 0:
            self.bars_held += 1
        else:
            self.bars_held = 0

        self.current_step += 1

        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = (
            1.0 - self.equity / self.peak_equity
            if self.peak_equity > 0
            else 0.0
        )
        self.max_observed_drawdown = max(
            self.max_observed_drawdown, drawdown
        )

        terminated_by_drawdown = (
            self.equity
            <= self.initial_balance * (1.0 - self.max_drawdown)
        )
        terminated = (
            self.current_step >= len(self.futures) - 1
            or terminated_by_drawdown
        )

        liquidation_cost = 0.0
        if terminated and self.position != 0:
            liquidation_cost = (
                self.equity
                * self.position_fraction
                * (self.transaction_cost + self.slippage)
            )
            self.equity = max(0.0, self.equity - liquidation_cost)
            self.total_costs += liquidation_cost
            self.total_trades += 1
            self.position = 0
            self.entry_price = None
            self.bars_held = 0

        self.balance = self.equity
        self.peak_equity = max(self.peak_equity, self.equity)

        drawdown = (
            1.0 - self.equity / self.peak_equity
            if self.peak_equity > 0
            else 0.0
        )
        self.max_observed_drawdown = max(
            self.max_observed_drawdown, drawdown
        )

        reward_result = self.reward_function.calculate(
            previous_equity=previous_equity,
            current_equity=self.equity,
            peak_equity=self.peak_equity,
        )
        reward = reward_result.reward

        self._episode_done = bool(terminated)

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
            "reward": float(reward),
            "drawdown_pct": drawdown * 100.0,
            "max_drawdown_pct": self.max_observed_drawdown * 100.0,
            "total_trades": self.total_trades,
            "total_costs": self.total_costs,
            "terminated_by_drawdown": bool(terminated_by_drawdown),
        }

        return (
            self._observation(),
            float(reward),
            bool(terminated),
            False,
            info,
        )

    def render(self):
        print(
            f"Step={self.current_step} "
            f"Equity={self.equity:.2f} "
            f"Position={self.position} "
            f"Drawdown={self.max_observed_drawdown:.2%} "
            f"Trades={self.total_trades}"
        )
