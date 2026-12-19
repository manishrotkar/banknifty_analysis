"""Independent v2 PPO trainer supporting 5m, 15m, 1h, and 1d timeframes."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

import numpy as np
import torch
from django.utils import timezone as django_timezone
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.options_aware_v2_dataset import (
    SUPPORTED_TIMEFRAMES,
    V2_FEATURE_GROUPS,
    V2_FEATURE_NAMES,
    build_options_aware_v2_datasets,
)
from rl_prediction.models import RLTrainingRun
from rl_prediction.options_aware.v2_environment import (
    TRADING_MODES,
    OptionsAwareV2TradingEnv,
    evaluate_v2_datasets,
)
from rl_prediction.options_aware.trainer import (
    CPU_THREADS,
    DEFAULT_TIMESTEPS,
    TRAIN_FRACTION,
    OptionsAwareProgressCallback,
    _fit_shared_processor,
    _split_contracts_chronologically,
    _transform_validation,
    _write_json_atomic,
)
from rl_prediction.options_aware.v2_feature_processor import (
    OptionsAwareV2FeatureProcessor,
)

ARTIFACT_ROOT_V2 = (
    Path.home() / ".local/share/isoquant/rl_prediction/options_aware_v2_models"
)
FEATURE_SETS = ("full", "futures_options")


def _apply_feature_set_mask(matrices, feature_set):
    if feature_set == "futures_options":
        s_col, e_col = V2_FEATURE_GROUPS["technicals_and_candle_patterns"]
        out = []
        for mat in matrices:
            m = mat.copy()
            m[:, s_col:e_col] = 0.0
            out.append(m)
        return out
    return matrices


def _fit_v2_processor(training_datasets):
    processor = OptionsAwareV2FeatureProcessor()
    _fit_shared_processor(processor, [ds.observations for ds in training_datasets])
    for col in processor.SIGNED_UNIT_COLUMNS:
        processor.median_[col] = 0.0
        processor.scale_[col] = 1.0
    return processor


def audit_v2_datasets(symbol, timeframe="5m"):
    """Return dry-run dataset audit statistics without running PPO."""
    symbol = str(symbol).upper().strip()
    timeframe = str(timeframe).strip()
    datasets = build_options_aware_v2_datasets(symbol=symbol, timeframe=timeframe)
    train_ds, val_ds, split_meta, cutoff = _split_contracts_chronologically(datasets)
    processor = _fit_v2_processor(train_ds)
    train_mats = [processor.transform(ds.observations) for ds in train_ds]
    train_by_cid = {ds.contract_id: ds for ds in train_ds}
    val_mats = [
        _transform_validation(processor, train_by_cid[ds.contract_id], ds)
        for ds in val_ds
    ]

    pcr_rel_col = V2_FEATURE_NAMES.index("pcr_oi_reliable")
    opt_avail_col = V2_FEATURE_NAMES.index("option_data_available")
    next_avail_col = V2_FEATURE_NAMES.index("next_fut_available")
    total_rows = sum(len(ds.timestamps) for ds in datasets)
    opt_valid = sum(int(np.sum(ds.observations[:, opt_avail_col] > 0.5)) for ds in datasets)
    pcr_rel = sum(int(np.sum(ds.observations[:, pcr_rel_col] > 0.5)) for ds in datasets)
    next_ov = sum(int(np.sum(ds.observations[:, next_avail_col] > 0.5)) for ds in datasets)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "feature_count": len(V2_FEATURE_NAMES),
        "contracts": [ds.contract_symbol for ds in datasets],
        "total_rows": total_rows,
        "option_available_pct": round(opt_valid / total_rows * 100.0, 2) if total_rows else 0.0,
        "pcr_reliable_pct": round(pcr_rel / total_rows * 100.0, 2) if total_rows else 0.0,
        "next_contract_overlap_pct": round(next_ov / total_rows * 100.0, 2) if total_rows else 0.0,
        "chronological_cutoff": str(cutoff),
        "split": split_meta,
        "train_shapes": [list(m.shape) for m in train_mats],
        "val_shapes": [list(m.shape) for m in val_mats],
    }


def _compute_group_feature_importance(model, val_ds, val_mats, baseline_results, position_fraction=0.25, mode="legacy", seed=42):
    rng = np.random.default_rng(seed)
    base_reward = float(baseline_results["total_reward"])
    base_return = float(baseline_results["portfolio_return_pct"])
    groups = {}
    impacts = {}

    for group_name, (start_col, end_col) in V2_FEATURE_GROUPS.items():
        perturbed = []
        for mat in val_mats:
            m = mat.copy()
            perm = rng.permutation(len(m))
            m[:, start_col:end_col] = m[perm, start_col:end_col]
            perturbed.append(m)

        res = evaluate_v2_datasets(model=model, datasets=val_ds, processed_features=perturbed, position_fraction=position_fraction, mode=mode, deterministic=True)
        r_drop = max(0.0, base_reward - float(res["total_reward"]))
        ret_drop = max(0.0, base_return - float(res["portfolio_return_pct"]))
        impacts[group_name] = r_drop
        groups[group_name] = {
            "columns": [start_col, end_col],
            "reward_drop": r_drop,
            "return_drop_pct": ret_drop,
            "perturbed_return_pct": float(res["portfolio_return_pct"]),
        }

    total = sum(impacts.values())
    for name, item in groups.items():
        item["normalized_weight_pct"] = round(impacts[name] / total * 100.0, 2) if total > 0 else 0.0

    return {
        "method": "validation_group_permutation",
        "baseline_total_reward": base_reward,
        "baseline_portfolio_return_pct": base_return,
        "groups": groups,
    }


def _validate_v2_params(timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set="full"):
    timeframe = str(timeframe).strip()
    mode = str(mode).strip()
    total_timesteps = int(total_timesteps)
    position_fraction = float(position_fraction)
    ent_coef = float(ent_coef)
    if total_timesteps < 1_000:
        raise ValueError("total_timesteps must be at least 1000.")
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}.")
    if mode not in TRADING_MODES:
        raise ValueError(f"Unsupported mode: {mode}.")
    if not 0 < position_fraction <= 1.0:
        raise ValueError("position_fraction must be in (0, 1].")
    if ent_coef < 0:
        raise ValueError("ent_coef cannot be negative.")
    feature_set = str(feature_set).strip()
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature_set: {feature_set}.")
    return timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set


def _run_v2_ppo_core(
    *, symbol_label, timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set="full",
    train_ds, train_mats, val_ds, val_mats, split_meta, cutoff,
    processor_state, processor_version, extra_metrics=None,
):
    torch.set_num_threads(CPU_THREADS)
    run_id = uuid.uuid4().hex
    run_dir = ARTIFACT_ROOT_V2 / run_id
    base_metrics = {
        "version": "2.0", "symbol": symbol_label, "timeframe": timeframe,
        "mode": mode, "feature_set": feature_set, "position_fraction": position_fraction, "ent_coef": ent_coef,
        "contract_count": len(train_ds), "target_timesteps": total_timesteps,
        "training_fraction": TRAIN_FRACTION, "chronological_cutoff": str(cutoff),
        "feature_count": len(V2_FEATURE_NAMES), "feature_groups": V2_FEATURE_GROUPS,
        "contracts": split_meta, **(extra_metrics or {}),
    }
    RLTrainingRun.objects.using("rl").create(
        run_id=run_id, algorithm="PPO_OPTIONS_AWARE_V2", status="RUNNING",
        started_at=django_timezone.now(), training_samples=0, reward_total=0.0,
        metrics=base_metrics, artifact_path=str(run_dir),
    )
    vec_env = None
    train_mats = _apply_feature_set_mask(train_mats, feature_set)
    val_mats = _apply_feature_set_mask(val_mats, feature_set)
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        vec_env = DummyVecEnv([
            (lambda d=ds, m=mat: OptionsAwareV2TradingEnv(
                futures_candles=d.futures_candles, processed_features=m,
                position_fraction=position_fraction, mode=mode,
            ))
            for ds, mat in zip(train_ds, train_mats)
        ])
        model = PPO(
            policy="MlpPolicy", env=vec_env, learning_rate=3e-4, n_steps=256,
            batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.20,
            ent_coef=ent_coef, vf_coef=0.50, max_grad_norm=0.50,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
            tensorboard_log=None, device="cpu", verbose=1, seed=42,
        )
        cb = OptionsAwareProgressCallback(run_id=run_id, target_timesteps=total_timesteps, base_metrics=base_metrics)
        model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
        val_res = evaluate_v2_datasets(
            model=model, datasets=val_ds, processed_features=val_mats,
            position_fraction=position_fraction, mode=mode, deterministic=True,
        )
        imp = _compute_group_feature_importance(
            model, val_ds, val_mats, val_res, position_fraction=position_fraction, mode=mode,
        )
        model.save(str(run_dir / "policy"))
        _write_json_atomic(run_dir / "feature_processor.json", processor_state)
        metadata = {
            **base_metrics, "run_id": run_id, "algorithm": "PPO_OPTIONS_AWARE_V2",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_timesteps": int(model.num_timesteps),
            "feature_processor_version": processor_version,
            "feature_importance": imp, "validation": val_res,
        }
        _write_json_atomic(run_dir / "metadata.json", metadata)
        RLTrainingRun.objects.using("rl").filter(run_id=run_id).update(
            status="COMPLETED", finished_at=django_timezone.now(),
            training_samples=int(model.num_timesteps),
            reward_total=float(val_res["total_reward"]),
            metrics=metadata, feature_importance=imp,
            artifact_path=str(run_dir / "policy.zip"),
        )
        return {
            "run_id": run_id, "artifact_path": str(run_dir / "policy.zip"),
            "timesteps": int(model.num_timesteps), "validation": val_res, "feature_importance": imp,
        }
    except Exception as exc:
        cur = RLTrainingRun.objects.using("rl").filter(run_id=run_id).values_list("metrics", flat=True).first()
        fail = dict(cur) if isinstance(cur, dict) else {}
        fail.update({**base_metrics, "error": str(exc), "error_type": type(exc).__name__})
        RLTrainingRun.objects.using("rl").filter(run_id=run_id).update(
            status="FAILED", finished_at=django_timezone.now(), metrics=fail,
        )
        raise
    finally:
        if vec_env is not None:
            vec_env.close()


def train_options_aware_v2_symbol_timeframe(
    symbol, timeframe="5m", total_timesteps=DEFAULT_TIMESTEPS,
    mode="legacy", position_fraction=0.25, ent_coef=0.01, feature_set="full",
):
    """Train one shared v2 PPO policy across expiry-matched contracts for one symbol."""
    symbol = str(symbol).upper().strip()
    timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set = _validate_v2_params(
        timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set,
    )
    datasets = build_options_aware_v2_datasets(symbol=symbol, timeframe=timeframe)
    train_ds, val_ds, split_meta, cutoff = _split_contracts_chronologically(datasets)
    processor = _fit_v2_processor(train_ds)
    train_mats = [processor.transform(ds.observations) for ds in train_ds]
    train_by_cid = {ds.contract_id: ds for ds in train_ds}
    val_mats = [_transform_validation(processor, train_by_cid[ds.contract_id], ds) for ds in val_ds]
    return _run_v2_ppo_core(
        symbol_label=symbol, timeframe=timeframe, total_timesteps=total_timesteps,
        mode=mode, position_fraction=position_fraction, ent_coef=ent_coef, feature_set=feature_set,
        train_ds=train_ds, train_mats=train_mats, val_ds=val_ds, val_mats=val_mats,
        split_meta=split_meta, cutoff=cutoff,
        processor_state=processor.get_state(), processor_version=processor.VERSION,
        extra_metrics={"pooled": False},
    )


def train_options_aware_v2_pooled(
    timeframe="1h", total_timesteps=100_000, mode="long_only",
    position_fraction=0.25, ent_coef=0.01, feature_set="full", symbols=None,
):
    """Train one shared v2 PPO policy across isolated contracts of all banking symbols."""
    timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set = _validate_v2_params(
        timeframe, total_timesteps, mode, position_fraction, ent_coef, feature_set,
    )
    symbols = tuple(str(s).upper().strip() for s in (symbols or SUPPORTED_SYMBOLS))
    datasets = []
    for sym in symbols:
        datasets.extend(build_options_aware_v2_datasets(symbol=sym, timeframe=timeframe))
    train_ds, val_ds, split_meta, cutoff = _split_contracts_chronologically(datasets)
    proc_by_cid = {ds.contract_id: _fit_v2_processor([ds]) for ds in train_ds}
    train_mats = [proc_by_cid[ds.contract_id].transform(ds.observations) for ds in train_ds]
    train_by_cid = {ds.contract_id: ds for ds in train_ds}
    val_pairs = [
        (ds, _transform_validation(proc_by_cid[ds.contract_id], train_by_cid[ds.contract_id], ds))
        for ds in val_ds if ds.contract_id in proc_by_cid
    ]
    val_ds = [p[0] for p in val_pairs]
    val_mats = [p[1] for p in val_pairs]
    processor_state = {
        "version": "2.0-pooled",
        "processors": {ds.contract_symbol: proc_by_cid[ds.contract_id].get_state() for ds in train_ds},
    }
    return _run_v2_ppo_core(
        symbol_label="ALL", timeframe=timeframe, total_timesteps=total_timesteps,
        mode=mode, position_fraction=position_fraction, ent_coef=ent_coef, feature_set=feature_set,
        train_ds=train_ds, train_mats=train_mats, val_ds=val_ds, val_mats=val_mats,
        split_meta=split_meta, cutoff=cutoff,
        processor_state=processor_state, processor_version="2.0-pooled",
        extra_metrics={"pooled": True, "symbols": list(symbols)},
    )
