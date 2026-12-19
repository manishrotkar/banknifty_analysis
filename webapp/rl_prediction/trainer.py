"""PPO training and chronological validation for the RL Prediction Agent.

Training is paper-trading simulation only. No broker connectivity exists here.
Each contract is a separate environment; contract prices are never concatenated.
"""

import os
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone as dt_timezone

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from django.db import transaction

from .environment import PaperTradingEnv
from .models import RLTrainingRun
from .data.historical_dataset import (
    iter_historical_datasets,
    SUPPORTED_TIMEFRAMES,
)


ARTIFACT_ROOT = (
    Path.home()
    / ".local/share/isoquant/rl_prediction/models"
)

DEFAULT_TIMESTEPS = 50_000
TRAIN_FRACTION = 0.80
CPU_THREADS = 12


def configure_cpu():
    """Configure PyTorch for the available CPU resources."""
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(CPU_THREADS)
    except RuntimeError:
        # Inter-op configuration may already be locked by PyTorch.
        pass


def split_contract_dataset(dataset, train_fraction=TRAIN_FRACTION):
    """Chronologically split one contract without crossing its boundary."""
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1).")

    split = int(len(dataset.candles) * train_fraction)

    if split < 3 or len(dataset.candles) - split < 3:
        return None

    train = dataset.candles[:split].copy()
    validation = dataset.candles[split:].copy()

    return train, validation



def split_contract_datasets(datasets, train_fraction=TRAIN_FRACTION):
    """Split contracts using one shared chronological timestamp cutoff.

    Returns a list of dictionaries containing each original dataset,
    its training candles, validation candles, and validation context.
    Contracts remain isolated; only their timestamps determine the cutoff.
    """
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1).")

    datasets = list(datasets)
    if not datasets:
        return []

    # Validate every contract before building the shared timestamp union.
    for dataset in datasets:
        if len(dataset.timestamps) != len(dataset.candles):
            raise ValueError(
                f"Timestamp/candle length mismatch: "
                f"{dataset.provider_symbol} {dataset.timeframe}"
            )

        if any(
            current <= previous
            for previous, current in zip(
                dataset.timestamps,
                dataset.timestamps[1:],
            )
        ):
            raise ValueError(
                f"Timestamps must be strictly increasing with no duplicates: "
                f"{dataset.provider_symbol} {dataset.timeframe}"
            )

    all_timestamps = sorted({
        timestamp
        for dataset in datasets
        for timestamp in dataset.timestamps
    })

    if len(all_timestamps) < 6:
        return []

    cutoff_index = int(len(all_timestamps) * train_fraction)

    if cutoff_index < 3 or len(all_timestamps) - cutoff_index < 3:
        return []

    cutoff = all_timestamps[cutoff_index]
    results = []

    for dataset in datasets:
        train_indices = [
            i for i, timestamp in enumerate(dataset.timestamps)
            if timestamp < cutoff
        ]
        validation_indices = [
            i for i, timestamp in enumerate(dataset.timestamps)
            if timestamp >= cutoff
        ]

        if len(train_indices) < 25 or len(validation_indices) < 3:
            continue

        # The dataset iterator is expected to yield chronological rows.
        if train_indices != list(range(len(train_indices))):
            raise ValueError(
                f"Training timestamps are not chronological: "
                f"{dataset.provider_symbol}"
            )

        if validation_indices != list(
            range(len(train_indices), len(dataset.timestamps))
        ):
            raise ValueError(
                f"Validation timestamps are not chronological or "
                f"not contiguous: {dataset.provider_symbol}"
            )

        train_data = dataset.candles[train_indices].copy()
        validation_data = dataset.candles[validation_indices].copy()

        context_count = 25
        validation_context = train_data[-context_count:].copy()

        results.append({
            "dataset": dataset,
            "cutoff": cutoff,
            "train_data": train_data,
            "validation_data": validation_data,
            "validation_context": validation_context,
            "validation_timestamps": dataset.timestamps[
                len(train_indices) - context_count:
            ],
        })

    return results


def evaluate_model(model, validation_datasets):
    """Evaluate deterministically on unseen chronological contract tails."""
    results = []

    for dataset in validation_datasets:
        env = PaperTradingEnv(dataset.candles, start_index=25)
        observation, _ = env.reset()
        terminated = False
        truncated = False
        rewards = []

        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(
                int(action)
            )
            rewards.append(float(reward))

        results.append({
            "symbol": dataset.symbol,
            "contract": dataset.provider_symbol,
            "timeframe": dataset.timeframe,
            "validation_candles": dataset.sample_count - 25,
            "validation_context_candles": 25,
            "final_equity": float(info["equity"]),
            "return_pct": (
                float(info["equity"]) / env.initial_balance - 1
            ) * 100,
            "max_drawdown_pct": float(env.max_observed_drawdown) * 100,
            "total_trades": int(env.total_trades),
            "total_costs": float(env.total_costs),
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "total_reward": float(np.sum(rewards)),
        })

    if not results:
        raise ValueError("No validation episodes were available.")

    returns = [item["return_pct"] for item in results]
    drawdowns = [item["max_drawdown_pct"] for item in results]

    return {
        "episodes": len(results),
        "total_reward": float(sum(item["total_reward"] for item in results)),
        "mean_episode_reward": float(np.mean([item["total_reward"] for item in results])),
        "mean_return_pct": float(np.mean(returns)),
        "median_return_pct": float(np.median(returns)),
        "worst_return_pct": float(np.min(returns)),
        "mean_max_drawdown_pct": float(np.mean(drawdowns)),
        "profitable_episode_fraction": float(
            np.mean(np.asarray(returns) > 0)
        ),
        "contracts": results,
    }



class TrainingProgressCallback(BaseCallback):
    """Persist PPO progress for the RL dashboard."""

    def __init__(self, run, total_timesteps, update_interval=1000):
        super().__init__(verbose=0)
        self.run = run
        self.total_timesteps = total_timesteps
        self.update_interval = update_interval
        self.started_at = None
        self.last_update = 0

    def _on_training_start(self):
        self.started_at = datetime.now(dt_timezone.utc)

    def _on_step(self):
        if self.num_timesteps - self.last_update >= self.update_interval:
            self.last_update = self.num_timesteps
            self._save_progress()
        return True

    def _on_training_end(self):
        self._save_progress()

    def _save_progress(self):
        now = datetime.now(dt_timezone.utc)
        elapsed = (now - self.started_at).total_seconds()
        episode_rewards = [
            float(item["r"])
            for item in self.model.ep_info_buffer
            if "r" in item
        ]

        self.run.metrics = {
            **(self.run.metrics or {}),
            "progress": {
                "current_timesteps": int(self.num_timesteps),
                "total_timesteps": self.total_timesteps,
                "progress_pct": min(
                    100.0,
                    self.num_timesteps / self.total_timesteps * 100,
                ),
                "elapsed_seconds": round(elapsed, 1),
                "mean_episode_reward": (
                    float(np.mean(episode_rewards))
                    if episode_rewards else None
                ),
                "updated_at": now.isoformat(),
            },
        }
        self.run.save(using="rl", update_fields=["metrics"])



def train_symbol_timeframe(
    symbol,
    timeframe,
    total_timesteps=DEFAULT_TIMESTEPS,
    train_fraction=TRAIN_FRACTION,
    learning_rate=3e-4,
    seed=42,
):
    """Train one PPO model using isolated contract environments."""
    symbol = symbol.upper().strip()

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    if total_timesteps < 1_000:
        raise ValueError("total_timesteps must be at least 1000.")

    configure_cpu()
    run_id = uuid4().hex
    started = datetime.now(dt_timezone.utc)

    run = RLTrainingRun.objects.using("rl").create(
        run_id=run_id,
        algorithm="PPO",
        status="RUNNING",
        started_at=started,
        metrics={
            "symbol": symbol,
            "timeframe": timeframe,
            "total_timesteps": total_timesteps,
            "train_fraction": train_fraction,
            "cpu_threads": CPU_THREADS,
        },
    )

    try:
        datasets = list(iter_historical_datasets(
            symbols=[symbol],
            timeframes=[timeframe],
        ))

        training_arrays = []
        validation_datasets = []
        training_samples = 0

        from dataclasses import replace

        split_results = split_contract_datasets(
            datasets,
            train_fraction=train_fraction,
        )

        for item in split_results:
            dataset = item["dataset"]
            train_data = item["train_data"]
            validation_data = item["validation_data"]
            validation_context = item["validation_context"]

            training_arrays.append(train_data)
            training_samples += len(train_data)

            validation_datasets.append(replace(
                dataset,
                timestamps=item["validation_timestamps"],
                candles=np.concatenate(
                    [validation_context, validation_data], axis=0
                ),
            ))

        if not training_arrays or not validation_datasets:
            raise ValueError(
                f"Insufficient historical data for {symbol} {timeframe}."
            )

        env_fns = [
            (lambda data=data: PaperTradingEnv(data))
            for data in training_arrays
        ]
        vector_env = DummyVecEnv(env_fns)

        model = PPO(
            "MlpPolicy",
            vector_env,
            learning_rate=learning_rate,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=0,
            seed=seed,
            device="cpu",
            policy_kwargs={
                "net_arch": {"pi": [128, 128], "vf": [128, 128]},
            },
        )

        progress_callback = TrainingProgressCallback(
            run, total_timesteps
        )
        model.learn(
            total_timesteps=total_timesteps,
            callback=progress_callback,
        )

        validation_metrics = evaluate_model(
            model,
            validation_datasets,
        )

        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        artifact = ARTIFACT_ROOT / (
            f"{symbol}_{timeframe}_{run_id}.zip"
        )
        model.save(str(artifact))

        finished = datetime.now(dt_timezone.utc)
        metrics = {
            "symbol": symbol,
            "timeframe": timeframe,
            "total_timesteps": total_timesteps,
            "training_contracts": len(training_arrays),
            "validation": validation_metrics,
            "cpu_threads": CPU_THREADS,
            "device": "cpu",
            "progress": (run.metrics or {}).get("progress", {}),
        }

        with transaction.atomic(using="rl"):
            run.status = "COMPLETED"
            run.finished_at = finished
            run.training_samples = training_samples
            run.reward_total = validation_metrics["total_reward"]
            run.metrics = metrics
            run.artifact_path = str(artifact)
            run.save(using="rl")

        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "artifact_path": str(artifact),
            "training_samples": training_samples,
            "metrics": metrics,
        }

    except Exception as exc:
        run.status = "FAILED"
        run.finished_at = datetime.now(dt_timezone.utc)
        run.metrics = {
            **(run.metrics or {}),
            "error": str(exc),
        }
        run.save(using="rl")
        raise
