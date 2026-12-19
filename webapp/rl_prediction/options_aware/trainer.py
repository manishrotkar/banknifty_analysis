"""Independent PPO trainer for options-aware paper-trading models."""

import json
import os
from bisect import bisect_left
import tempfile
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from django.utils import timezone as django_timezone

from rl_prediction.data.options_aware_dataset import (
    build_options_aware_datasets,
)
from rl_prediction.models import RLTrainingRun
from rl_prediction.options_aware.environment import OptionsAwareTradingEnv
from rl_prediction.options_aware.evaluation import evaluate_datasets
from rl_prediction.options_aware.feature_processor import (
    OptionsAwareFeatureProcessor,
)


ARTIFACT_ROOT = (
    Path.home()
    / ".local/share/isoquant/rl_prediction/options_aware_models"
)

DEFAULT_TIMESTEPS = 50_000
TRAIN_FRACTION = 0.80
MINIMUM_CONTRACT_ROWS = 100
VALIDATION_CONTEXT_ROWS = 1
CPU_THREADS = 6
PROGRESS_INTERVAL = 1_000


def _fit_shared_processor(processor, training_matrices):
    """Fit robust statistics without joining unrelated price histories.

    The processor's domain transformation is applied independently to
    each contract. Only the transformed training observations are pooled
    for shared median/IQR statistics.
    """
    if not training_matrices:
        raise ValueError("No training matrices supplied.")

    transformed_parts = [
        processor._domain_transform(matrix)
        for matrix in training_matrices
    ]

    transformed = np.vstack(transformed_parts)

    processor.feature_count_ = transformed.shape[1]
    processor.median_ = np.median(transformed, axis=0)

    q25 = np.percentile(transformed, 25, axis=0)
    q75 = np.percentile(transformed, 75, axis=0)

    processor.scale_ = np.maximum(
        q75 - q25,
        processor.minimum_iqr,
    )

    for column in processor.BINARY_COLUMNS:
        processor.median_[column] = 0.0
        processor.scale_[column] = 1.0

    processor.fitted_ = True
    return processor


def _split_contracts_chronologically(datasets):
    """Apply one global timestamp cutoff without joining contract prices."""
    if not datasets:
        raise ValueError("No datasets supplied.")

    all_timestamps = sorted({
        timestamp
        for dataset in datasets
        for timestamp in dataset.timestamps
    })

    if len(all_timestamps) < 10:
        raise ValueError("Insufficient distinct timestamps for splitting.")

    cutoff_index = int(len(all_timestamps) * TRAIN_FRACTION)
    cutoff_index = min(cutoff_index, len(all_timestamps) - 1)
    cutoff = all_timestamps[cutoff_index]

    training_datasets = []
    validation_datasets = []
    metadata = []

    for dataset in datasets:
        timestamps = dataset.timestamps

        if any(
            timestamps[index] >= timestamps[index + 1]
            for index in range(len(timestamps) - 1)
        ):
            raise ValueError(
                f"Timestamps are not strictly increasing: "
                f"{dataset.contract_symbol}"
            )

        split_index = bisect_left(timestamps, cutoff)

        if split_index >= 2:
            training = replace(
                dataset,
                timestamps=timestamps[:split_index],
                futures_candles=dataset.futures_candles[:split_index].copy(),
                option_features=dataset.option_features[:split_index].copy(),
            )
            training_datasets.append(training)
        else:
            training = None

        if len(timestamps) - split_index >= 2:
            validation = replace(
                dataset,
                timestamps=timestamps[split_index:],
                futures_candles=dataset.futures_candles[split_index:].copy(),
                option_features=dataset.option_features[split_index:].copy(),
            )
            validation_datasets.append(validation)
        else:
            validation = None

        if training is None and validation is None:
            continue

        metadata.append({
            "contract_id": dataset.contract_id,
            "contract_symbol": dataset.contract_symbol,
            "expiry_date": str(dataset.expiry_date),
            "total_rows": len(timestamps),
            "training_rows": 0 if training is None else len(training.timestamps),
            "validation_rows": (
                0 if validation is None else len(validation.timestamps)
            ),
            "training_start": (
                None if training is None else str(training.timestamps[0])
            ),
            "training_end": (
                None if training is None else str(training.timestamps[-1])
            ),
            "validation_start": (
                None if validation is None else str(validation.timestamps[0])
            ),
            "validation_end": (
                None if validation is None else str(validation.timestamps[-1])
            ),
        })

    if not training_datasets:
        raise ValueError("No contracts have enough pre-cutoff training data.")

    if not validation_datasets:
        raise ValueError("No contracts have enough post-cutoff validation data.")

    return (
        training_datasets,
        validation_datasets,
        metadata,
        cutoff,
    )


def _transform_validation(processor, training, validation):
    """Preserve the previous training close for the first validation return."""
    context = training.observations[-VALIDATION_CONTEXT_ROWS:]

    validation_with_context = np.vstack([
        context,
        validation.observations,
    ])

    transformed = processor.transform(validation_with_context)

    # Remove the context row; retain only genuine validation observations.
    return transformed[VALIDATION_CONTEXT_ROWS:]


def _write_json_atomic(path, payload):
    """Write JSON through a temporary file and atomically replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp_path, path)

    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


class OptionsAwareProgressCallback(BaseCallback):
    """Persist independent options-aware training progress."""

    def __init__(
        self,
        run_id,
        target_timesteps,
        progress_interval=PROGRESS_INTERVAL,
        base_metrics=None,
        verbose=0,
    ):
        super().__init__(verbose)

        self.run_id = run_id
        self.target_timesteps = int(target_timesteps)
        self.progress_interval = int(progress_interval)
        self.base_metrics = dict(base_metrics or {})
        self.last_saved = 0

    def _on_step(self):
        if (
            self.num_timesteps - self.last_saved
            < self.progress_interval
            and self.num_timesteps < self.target_timesteps
        ):
            return True

        RLTrainingRun.objects.using("rl").filter(
            run_id=self.run_id
        ).update(
            training_samples=int(self.num_timesteps),
            metrics={
                **self.base_metrics,
                "progress": {
                    "timesteps": int(self.num_timesteps),
                    "target_timesteps": self.target_timesteps,
                    "algorithm": "PPO_OPTIONS_AWARE",
                },
            },
        )

        self.last_saved = int(self.num_timesteps)
        return True


def train_options_aware_symbol_timeframe(
    symbol,
    timeframe="5m",
    total_timesteps=DEFAULT_TIMESTEPS,
):
    """Train one shared PPO policy across separate futures contracts."""

    symbol = str(symbol).upper().strip()
    timeframe = str(timeframe).strip()
    total_timesteps = int(total_timesteps)

    if total_timesteps < 1_000:
        raise ValueError("total_timesteps must be at least 1000.")

    if timeframe != "5m":
        raise ValueError(
            "Options-aware historical training currently supports 5m only."
        )

    # Limit CPU usage on the local machine.
    torch.set_num_threads(CPU_THREADS)

    datasets = build_options_aware_datasets(
        symbol=symbol,
        timeframe=timeframe,
    )

    if not datasets:
        raise ValueError(f"No options-aware datasets found for {symbol}.")

    (
        training_datasets,
        validation_datasets,
        split_metadata,
        chronological_cutoff,
    ) = _split_contracts_chronologically(datasets)

    training_matrices = [
        dataset.observations
        for dataset in training_datasets
    ]

    processor = OptionsAwareFeatureProcessor()

    _fit_shared_processor(
        processor,
        training_matrices,
    )

    transformed_training = [
        processor.transform(dataset.observations)
        for dataset in training_datasets
    ]

    training_by_contract = {
        dataset.contract_id: dataset
        for dataset in training_datasets
    }

    transformed_validation = []

    for validation in validation_datasets:
        training = training_by_contract.get(validation.contract_id)

        if training is None:
            raise ValueError(
                "Validation contract has no corresponding training context: "
                f"{validation.contract_symbol}"
            )

        transformed_validation.append(
            _transform_validation(processor, training, validation)
        )

    # Check every environment before creating a training record.
    for dataset, features in zip(
        training_datasets,
        transformed_training,
    ):
        if len(dataset.futures_candles) != len(features):
            raise ValueError(
                f"Training feature mismatch: {dataset.contract_symbol}"
            )

    run_id = uuid.uuid4().hex
    run_directory = ARTIFACT_ROOT / run_id

    run = RLTrainingRun.objects.using("rl").create(
        run_id=run_id,
        algorithm="PPO_OPTIONS_AWARE",
        status="RUNNING",
        started_at=django_timezone.now(),
        training_samples=0,
        reward_total=0.0,
        metrics={
            "symbol": symbol,
            "timeframe": timeframe,
            "contract_count": len(training_datasets),
            "target_timesteps": total_timesteps,
            "training_fraction": TRAIN_FRACTION,
            "chronological_cutoff": str(chronological_cutoff),
            "feature_count": processor.feature_count_,
            "action_space": {
                "0": "HOLD",
                "1": "LONG",
                "2": "SHORT",
            },
            "contracts": split_metadata,
        },
        artifact_path=str(run_directory),
    )

    vector_environment = None

    try:
        # Create artifacts only after the database run record exists.
        run_directory.mkdir(parents=True, exist_ok=False)

        environment_functions = []

        for dataset, features in zip(
            training_datasets,
            transformed_training,
        ):
            def make_environment(ds=dataset, matrix=features):
                return OptionsAwareTradingEnv(
                    futures_candles=ds.futures_candles,
                    processed_features=matrix,
                )

            environment_functions.append(make_environment)

        vector_environment = DummyVecEnv(environment_functions)

        model = PPO(
            policy="MlpPolicy",
            env=vector_environment,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.20,
            ent_coef=0.01,
            vf_coef=0.50,
            max_grad_norm=0.50,
            policy_kwargs={
                "net_arch": {
                    "pi": [128, 128],
                    "vf": [128, 128],
                }
            },
            tensorboard_log=None,
            device="cpu",
            verbose=1,
            seed=42,
        )

        callback = OptionsAwareProgressCallback(
            run_id=run_id,
            target_timesteps=total_timesteps,
            base_metrics={
                "symbol": symbol,
                "timeframe": timeframe,
                "contract_count": len(training_datasets),
                "target_timesteps": total_timesteps,
                "training_fraction": TRAIN_FRACTION,
                "chronological_cutoff": str(chronological_cutoff),
                "contracts": split_metadata,
            },
        )

        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )

        # Evaluate on untouched chronological validation data.
        validation_results = evaluate_datasets(
            model=model,
            datasets=validation_datasets,
            processed_features=transformed_validation,
            deterministic=True,
        )

        model_path = run_directory / "policy"
        model.save(str(model_path))

        _write_json_atomic(
            run_directory / "feature_processor.json",
            processor.get_state(),
        )

        metadata = {
            "run_id": run_id,
            "algorithm": "PPO_OPTIONS_AWARE",
            "symbol": symbol,
            "timeframe": timeframe,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_timesteps": int(model.num_timesteps),
            "feature_count": processor.feature_count_,
            "feature_processor_version": processor.VERSION,
            "reward_function": {
                "version": "1.0",
                "max_drawdown": 0.20,
                "drawdown_penalty": 0.10,
                "reward_scale": 100.0,
            },
            "ppo": {
                "learning_rate": 3e-4,
                "n_steps": 256,
                "batch_size": 64,
                "n_epochs": 10,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.20,
                "ent_coef": 0.01,
                "device": "cpu",
            },
            "contracts": split_metadata,
            "validation": validation_results,
        }

        _write_json_atomic(
            run_directory / "metadata.json",
            metadata,
        )

        RLTrainingRun.objects.using("rl").filter(
            run_id=run_id
        ).update(
            status="COMPLETED",
            finished_at=django_timezone.now(),
            training_samples=int(model.num_timesteps),
            reward_total=float(validation_results["total_reward"]),
            metrics=metadata,
            artifact_path=str(run_directory / "policy.zip"),
        )

        return {
            "run_id": run_id,
            "artifact_path": str(run_directory / "policy.zip"),
            "timesteps": int(model.num_timesteps),
            "validation": validation_results,
        }

    except Exception as exc:
        # Preserve training configuration and any progress already recorded.
        current_metrics = (
            RLTrainingRun.objects.using("rl")
            .filter(run_id=run_id)
            .values_list("metrics", flat=True)
            .first()
        )

        failure_metrics = (
            dict(current_metrics)
            if isinstance(current_metrics, dict)
            else {}
        )
        failure_metrics.update({
            "symbol": symbol,
            "timeframe": timeframe,
            "error": str(exc),
            "error_type": type(exc).__name__,
        })

        RLTrainingRun.objects.using("rl").filter(
            run_id=run_id
        ).update(
            status="FAILED",
            finished_at=django_timezone.now(),
            metrics=failure_metrics,
        )

        raise

    finally:
        if vector_environment is not None:
            vector_environment.close()
