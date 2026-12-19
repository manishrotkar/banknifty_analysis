"""Isolated v2 paper-trading environment & evaluator with trading modes."""

from gymnasium import spaces
import numpy as np

from rl_prediction.options_aware.environment import OptionsAwareTradingEnv

TRADING_MODES = ("legacy", "both_flat", "long_only", "short_only")


class OptionsAwareV2TradingEnv(OptionsAwareTradingEnv):
    """Contract-isolated v2 environment supporting neutral FLAT exits and side modes."""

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
        mode="legacy",
    ):
        if mode not in TRADING_MODES:
            raise ValueError(f"Unsupported mode {mode!r}. Expected one of {TRADING_MODES}.")
        self.mode = mode
        super().__init__(
            futures_candles=futures_candles,
            processed_features=processed_features,
            initial_balance=initial_balance,
            position_fraction=position_fraction,
            transaction_cost=transaction_cost,
            slippage=slippage,
            max_drawdown=max_drawdown,
            drawdown_penalty=drawdown_penalty,
            reward_scale=reward_scale,
            start_index=start_index,
        )
        if mode in ("long_only", "short_only"):
            self.action_space = spaces.Discrete(2)
        else:
            self.action_space = spaces.Discrete(3)

    def _resolve_target_position(self, action):
        a = int(action)
        if self.mode == "legacy":
            return {0: self.position, 1: 1, 2: -1}[a]
        if self.mode == "both_flat":
            return {0: 0, 1: 1, 2: -1}[a]
        if self.mode == "long_only":
            return {0: 0, 1: 1}[a]
        return {0: 0, 1: -1}[a]

    def step(self, action):
        if self._episode_done:
            raise RuntimeError("Episode has ended. Call reset() before another step.")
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
        gap_pnl = self.equity * self.position_fraction * self.position * gap_return
        self.equity = max(0.0, self.equity + gap_pnl)

        target_position = self._resolve_target_position(action)
        trading_cost = 0.0
        if target_position != self.position:
            turnover = abs(target_position - self.position)
            trading_cost = (
                self.equity * self.position_fraction * turnover * (self.transaction_cost + self.slippage)
            )
            self.equity = max(0.0, self.equity - trading_cost)
            self.total_costs += trading_cost
            self.total_trades += 1
            self.position = target_position
            self.entry_price = next_open if target_position != 0 else None
            self.bars_held = 0

        intraday_return = next_close / next_open - 1.0
        intraday_pnl = self.equity * self.position_fraction * self.position * intraday_return
        self.equity = max(0.0, self.equity + intraday_pnl)
        self.bars_held = self.bars_held + 1 if self.position != 0 else 0
        self.current_step += 1

        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = 1.0 - self.equity / self.peak_equity if self.peak_equity > 0 else 0.0
        self.max_observed_drawdown = max(self.max_observed_drawdown, drawdown)
        terminated_by_drawdown = self.equity <= self.initial_balance * (1.0 - self.max_drawdown)
        terminated = self.current_step >= len(self.futures) - 1 or terminated_by_drawdown

        liquidation_cost = 0.0
        if terminated and self.position != 0:
            liquidation_cost = self.equity * self.position_fraction * (self.transaction_cost + self.slippage)
            self.equity = max(0.0, self.equity - liquidation_cost)
            self.total_costs += liquidation_cost
            self.total_trades += 1
            self.position = 0
            self.entry_price = None
            self.bars_held = 0

        self.balance = self.equity
        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = 1.0 - self.equity / self.peak_equity if self.peak_equity > 0 else 0.0
        self.max_observed_drawdown = max(self.max_observed_drawdown, drawdown)

        reward_result = self.reward_function.calculate(
            previous_equity=previous_equity, current_equity=self.equity, peak_equity=self.peak_equity
        )
        self._episode_done = bool(terminated)
        info = {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
            "trading_cost": trading_cost,
            "liquidation_cost": liquidation_cost,
            "reward": float(reward_result.reward),
            "drawdown_pct": drawdown * 100.0,
            "max_drawdown_pct": self.max_observed_drawdown * 100.0,
            "total_trades": self.total_trades,
            "total_costs": self.total_costs,
            "terminated_by_drawdown": bool(terminated_by_drawdown),
        }
        return self._observation(), float(reward_result.reward), bool(terminated), False, info


def evaluate_v2_contract(
    model, dataset, processed_features, initial_balance=100_000.0,
    position_fraction=0.25, mode="legacy", deterministic=True,
):
    """Evaluate one contract in OptionsAwareV2TradingEnv without joining histories."""
    candles = np.asarray(dataset.futures_candles, dtype=np.float64)
    features = np.asarray(processed_features, dtype=np.float32)
    env = OptionsAwareV2TradingEnv(
        futures_candles=candles, processed_features=features,
        initial_balance=initial_balance, position_fraction=position_fraction, mode=mode,
    )
    obs, _ = env.reset()
    equity_curve = [float(env.equity)]
    step_returns = []
    counts = {i: 0 for i in range(env.action_space.n)}
    total_reward, terminated = 0.0, False

    while not terminated:
        action, _ = model.predict(obs, deterministic=deterministic)
        a = int(np.asarray(action).item())
        counts[a] += 1
        prev_eq = env.equity
        obs, reward, terminated, truncated, info = env.step(a)
        if prev_eq > 0:
            step_returns.append(info["equity"] / prev_eq - 1.0)
        equity_curve.append(float(info["equity"]))
        total_reward += float(reward)
        if truncated:
            break

    eq = np.asarray(equity_curve, dtype=np.float64)
    rets = np.asarray(step_returns, dtype=np.float64)
    peaks = np.maximum.accumulate(eq)
    dds = np.divide(peaks - eq, peaks, out=np.zeros_like(eq), where=peaks > 0)
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float(np.mean(rets) / std * np.sqrt(len(rets))) if std > 0 else 0.0
    final_eq = float(eq[-1])
    net_profit = final_eq - float(initial_balance)
    if mode == "legacy":
        ac = {"hold": counts[0], "long": counts[1], "short": counts[2]}
    elif mode == "both_flat":
        ac = {"flat": counts[0], "long": counts[1], "short": counts[2]}
    elif mode == "long_only":
        ac = {"flat": counts[0], "long": counts[1], "short": 0}
    else:
        ac = {"flat": counts[0], "long": 0, "short": counts[1]}

    return {
        "symbol": dataset.symbol, "timeframe": dataset.timeframe, "mode": mode,
        "contract_id": dataset.contract_id, "contract_symbol": dataset.contract_symbol,
        "expiry_date": str(dataset.expiry_date), "samples": len(candles),
        "evaluation_steps": len(step_returns), "initial_balance": float(initial_balance),
        "final_equity": final_eq, "net_profit": float(net_profit),
        "gross_profit": float(net_profit + info["total_costs"]),
        "total_return_pct": (final_eq / initial_balance - 1.0) * 100.0,
        "max_drawdown_pct": float(np.max(dds) * 100.0), "sharpe_per_episode": sharpe,
        "total_reward": float(total_reward), "total_trades": int(info["total_trades"]),
        "total_costs": float(info["total_costs"]), "action_counts": ac,
        "equity_curve": eq.tolist(),
    }


def evaluate_v2_datasets(
    model, datasets, processed_features, initial_balance=100_000.0,
    position_fraction=0.25, mode="legacy", deterministic=True,
):
    """Aggregate contract-isolated v2 evaluations across validation datasets."""
    results = [
        evaluate_v2_contract(
            model=model, dataset=d, processed_features=f,
            initial_balance=initial_balance, position_fraction=position_fraction,
            mode=mode, deterministic=deterministic,
        )
        for d, f in zip(datasets, processed_features)
    ]
    tot_init = sum(r["initial_balance"] for r in results)
    tot_final = sum(r["final_equity"] for r in results)
    tot_profit = tot_final - tot_init
    return {
        "mode": mode, "position_fraction": float(position_fraction),
        "contract_count": len(results),
        "total_initial_balance": float(tot_init), "total_final_equity": float(tot_final),
        "total_net_profit": float(tot_profit),
        "portfolio_return_pct": float(tot_profit / tot_init * 100.0) if tot_init else 0.0,
        "total_evaluation_steps": sum(r["evaluation_steps"] for r in results),
        "total_trades": sum(r["total_trades"] for r in results),
        "total_costs": float(sum(r["total_costs"] for r in results)),
        "total_reward": float(sum(r["total_reward"] for r in results)),
        "mean_contract_return_pct": float(np.mean([r["total_return_pct"] for r in results])),
        "worst_contract_drawdown_pct": float(max(r["max_drawdown_pct"] for r in results)),
        "mean_contract_sharpe": float(np.mean([r["sharpe_per_episode"] for r in results])),
        "contracts": results,
    }
