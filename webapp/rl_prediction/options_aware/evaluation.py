"""Contract-isolated evaluation for options-aware PPO."""

import numpy as np

from rl_prediction.options_aware.environment import OptionsAwareTradingEnv


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def evaluate_contract(
    model,
    dataset,
    processed_features,
    initial_balance=100_000.0,
    deterministic=True,
):
    """Evaluate one futures contract without joining other price histories."""

    candles = np.asarray(dataset.futures_candles, dtype=np.float64)
    features = np.asarray(processed_features, dtype=np.float32)

    if len(candles) != len(features):
        raise ValueError("Candle and feature row counts do not match.")

    env = OptionsAwareTradingEnv(
        futures_candles=candles,
        processed_features=features,
        initial_balance=initial_balance,
    )

    observation, _ = env.reset()
    equity_curve = [float(env.equity)]
    step_returns = []
    action_counts = {0: 0, 1: 0, 2: 0}
    total_reward = 0.0
    terminated = False

    while not terminated:
        action, _ = model.predict(
            observation,
            deterministic=deterministic,
        )
        action = int(np.asarray(action).item())

        if action not in action_counts:
            raise ValueError(f"Model returned invalid action: {action}")

        action_counts[action] += 1

        previous_equity = env.equity

        observation, reward, terminated, truncated, info = env.step(
            action
        )

        if previous_equity > 0:
            step_returns.append(
                info["equity"] / previous_equity - 1.0
            )

        equity_curve.append(float(info["equity"]))
        total_reward += float(reward)

        if truncated:
            break

    equity = np.asarray(equity_curve, dtype=np.float64)
    returns = np.asarray(step_returns, dtype=np.float64)

    running_peak = np.maximum.accumulate(equity)
    drawdowns = np.divide(
        running_peak - equity,
        running_peak,
        out=np.zeros_like(equity),
        where=running_peak > 0,
    )

    if len(returns) > 1:
        return_std = float(np.std(returns, ddof=1))
        sharpe = (
            float(np.mean(returns) / return_std * np.sqrt(len(returns)))
            if return_std > 0
            else 0.0
        )
    else:
        sharpe = 0.0

    final_equity = float(equity[-1])
    net_profit = final_equity - float(initial_balance)

    return {
        "symbol": dataset.symbol,
        "timeframe": dataset.timeframe,
        "contract_id": dataset.contract_id,
        "contract_symbol": dataset.contract_symbol,
        "expiry_date": str(dataset.expiry_date),
        "samples": len(candles),
        "evaluation_steps": len(step_returns),
        "initial_balance": float(initial_balance),
        "final_equity": final_equity,
        "net_profit": float(net_profit),
        "total_return_pct": (
            final_equity / initial_balance - 1.0
        ) * 100.0,
        "max_drawdown_pct": float(np.max(drawdowns) * 100.0),
        "sharpe_per_episode": sharpe,
        "total_reward": float(total_reward),
        "total_trades": int(info["total_trades"]),
        "total_costs": float(info["total_costs"]),
        "action_counts": {
            "hold": action_counts[0],
            "long": action_counts[1],
            "short": action_counts[2],
        },
        "equity_curve": equity.tolist(),
    }


def evaluate_datasets(
    model,
    datasets,
    processed_features,
    initial_balance=100_000.0,
    deterministic=True,
):
    """Evaluate separate contracts and aggregate their portfolio results.

    processed_features must contain one transformed matrix per dataset,
    in the same order. All matrices must use a processor fitted only on
    training observations.
    """

    if len(datasets) != len(processed_features):
        raise ValueError(
            "Each dataset must have one processed feature matrix."
        )

    if not datasets:
        raise ValueError("No validation datasets were supplied.")

    results = []

    for dataset, features in zip(datasets, processed_features):
        results.append(
            evaluate_contract(
                model=model,
                dataset=dataset,
                processed_features=features,
                initial_balance=initial_balance,
                deterministic=deterministic,
            )
        )

    total_initial = sum(
        item["initial_balance"] for item in results
    )
    total_final = sum(
        item["final_equity"] for item in results
    )
    total_profit = total_final - total_initial

    total_steps = sum(
        item["evaluation_steps"] for item in results
    )
    total_trades = sum(
        item["total_trades"] for item in results
    )
    total_costs = sum(
        item["total_costs"] for item in results
    )
    total_reward = sum(
        item["total_reward"] for item in results
    )

    return {
        "contract_count": len(results),
        "total_initial_balance": float(total_initial),
        "total_final_equity": float(total_final),
        "total_net_profit": float(total_profit),
        "portfolio_return_pct": (
            _safe_ratio(total_profit, total_initial) * 100.0
        ),
        "total_evaluation_steps": total_steps,
        "total_trades": total_trades,
        "total_costs": float(total_costs),
        "total_reward": float(total_reward),
        "mean_contract_return_pct": float(
            np.mean([item["total_return_pct"] for item in results])
        ),
        "worst_contract_drawdown_pct": float(
            max(item["max_drawdown_pct"] for item in results)
        ),
        "mean_contract_sharpe": float(
            np.mean([item["sharpe_per_episode"] for item in results])
        ),
        "contracts": results,
    }
