"""Management command for options-aware PPO v2 training and dry-run audits."""

import fcntl
import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.options_aware_v2_dataset import SUPPORTED_TIMEFRAMES
from rl_prediction.options_aware.trainer import DEFAULT_TIMESTEPS
from rl_prediction.options_aware.v2_environment import TRADING_MODES
from rl_prediction.options_aware.v2_trainer import (
    FEATURE_SETS,
    audit_v2_datasets,
    train_options_aware_v2_pooled,
    train_options_aware_v2_symbol_timeframe,
)


LOCK_PATH = Path("/tmp/isoquant_options_aware_training.lock")


class Command(BaseCommand):
    help = (
        "Audit or train an independent v2 options-aware PPO model "
        "across 5m, 15m, 1h, or 1d."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbol",
            required=True,
            help="Underlying symbol (e.g. BANKNIFTY), or ALL with --dry-run.",
        )
        parser.add_argument(
            "--timeframe",
            default="5m",
            choices=list(SUPPORTED_TIMEFRAMES),
            help="Target timeframe: 5m, 15m, 1h, or 1d.",
        )
        parser.add_argument(
            "--timesteps",
            type=int,
            default=DEFAULT_TIMESTEPS,
            help="PPO training timesteps. Default: 50000.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Audit v2 datasets and train/validation splits without training.",
        )
        parser.add_argument(
            "--mode", default="legacy", choices=list(TRADING_MODES),
            help="Trading action mode: legacy, both_flat, long_only, short_only.",
        )
        parser.add_argument(
            "--position-fraction", type=float, default=0.25,
            help="Fraction of equity allocated per position (0, 1]. Default: 0.25.",
        )
        parser.add_argument(
            "--ent-coef", type=float, default=0.01,
            help="PPO entropy coefficient. Default: 0.01.",
        )
        parser.add_argument(
            "--pool", action="store_true",
            help="Pool all 12 symbols separate contract envs (requires --symbol ALL).",
        )
        parser.add_argument(
            "--feature-set", default="full", choices=list(FEATURE_SETS),
            help="Feature set: full (89) or futures_options (77, no technicals).",
        )

    def handle(self, *args, **options):
        symbol = options["symbol"].upper().strip()
        timeframe = options["timeframe"].strip()
        timesteps = options["timesteps"]
        dry_run = options["dry_run"]

        if dry_run:
            symbols = list(SUPPORTED_SYMBOLS) if symbol == "ALL" else [symbol]
            for sym in symbols:
                if sym not in SUPPORTED_SYMBOLS:
                    raise CommandError(f"Unsupported symbol: {sym}")
                report = audit_v2_datasets(sym, timeframe)
                s = report["split"][0]
                self.stdout.write(
                    f"{sym:10s} | {timeframe:3s} | feats={report['feature_count']} | "
                    f"contracts={report['contracts']} | rows={report['total_rows']:4d} | "
                    f"train/val={s['training_rows']}/{s['validation_rows']} | "
                    f"opt={report['option_available_pct']}% | "
                    f"pcr_rel={report['pcr_reliable_pct']}% | "
                    f"next_ov={report['next_contract_overlap_pct']}%"
                )
            return

        pool = options["pool"]
        if pool:
            if symbol != "ALL":
                raise CommandError("--pool requires --symbol ALL.")
        elif symbol not in SUPPORTED_SYMBOLS:
            raise CommandError(f"Unsupported symbol: {symbol}")

        if timesteps < 1_000:
            raise CommandError("Timesteps must be at least 1000.")

        try:
            with LOCK_PATH.open("a+") as lock_file:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise CommandError(
                        "Another options-aware PPO training process is already running."
                    ) from exc

                self.stdout.write(
                    self.style.NOTICE(
                        f"Starting OPTIONS-AWARE PPO v2 training: "
                        f"{symbol} {timeframe} ({options['mode']}), {timesteps:,} timesteps"
                    )
                )

                fn = train_options_aware_v2_pooled if pool else train_options_aware_v2_symbol_timeframe
                kwargs = dict(timeframe=timeframe, total_timesteps=timesteps, mode=options["mode"], position_fraction=options["position_fraction"], ent_coef=options["ent_coef"], feature_set=options["feature_set"])
                if not pool:
                    kwargs["symbol"] = symbol
                result = fn(**kwargs)

                validation = result["validation"]
                importance = result["feature_importance"]
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Training completed: {result['run_id']}\n"
                        f"Timesteps: {result['timesteps']:,}\n"
                        f"Validation return: {validation['portfolio_return_pct']:.4f}%\n"
                        f"Validation drawdown: {validation['worst_contract_drawdown_pct']:.4f}%\n"
                        f"Artifact: {result['artifact_path']}\n"
                        f"Learned group weights: {json.dumps(importance['groups'], indent=2)}"
                    )
                )
        except CommandError:
            raise
        except Exception as exc:
            raise CommandError(f"Options-aware PPO v2 training failed: {exc}") from exc
