"""Management command for options-aware PPO paper-trading training."""

import fcntl
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.options_aware.trainer import (
    DEFAULT_TIMESTEPS,
    train_options_aware_symbol_timeframe,
)


LOCK_PATH = Path("/tmp/isoquant_options_aware_training.lock")


class Command(BaseCommand):
    help = (
        "Train an independent options-aware PPO model "
        "using historical futures and options data."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbol",
            required=True,
            help="Underlying symbol, for example BANKNIFTY or SBIN.",
        )
        parser.add_argument(
            "--timeframe",
            default="5m",
            choices=["5m"],
            help="Historical options-aware timeframe. Currently 5m only.",
        )
        parser.add_argument(
            "--timesteps",
            type=int,
            default=DEFAULT_TIMESTEPS,
            help="PPO training timesteps. Default: 50000.",
        )

    def handle(self, *args, **options):
        symbol = options["symbol"].upper().strip()
        timeframe = options["timeframe"].strip()
        timesteps = options["timesteps"]

        if symbol not in SUPPORTED_SYMBOLS:
            raise CommandError(f"Unsupported symbol: {symbol}")

        if timesteps < 1_000:
            raise CommandError("Timesteps must be at least 1000.")

        try:
            with LOCK_PATH.open("a+") as lock_file:
                try:
                    fcntl.flock(
                        lock_file.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                except BlockingIOError as exc:
                    raise CommandError(
                        "Another options-aware PPO training process "
                        "is already running."
                    ) from exc

                self.stdout.write(
                    self.style.NOTICE(
                        f"Starting OPTIONS-AWARE PPO training: "
                        f"{symbol} {timeframe}, {timesteps:,} timesteps"
                    )
                )

                result = train_options_aware_symbol_timeframe(
                    symbol=symbol,
                    timeframe=timeframe,
                    total_timesteps=timesteps,
                )

                validation = result["validation"]

                self.stdout.write(
                    self.style.SUCCESS(
                        f"Training completed: {result['run_id']}\n"
                        f"Timesteps: {result['timesteps']:,}\n"
                        f"Validation return: "
                        f"{validation['portfolio_return_pct']:.4f}%\n"
                        f"Validation drawdown: "
                        f"{validation['worst_contract_drawdown_pct']:.4f}%\n"
                        f"Artifact: {result['artifact_path']}"
                    )
                )

        except CommandError:
            raise
        except Exception as exc:
            raise CommandError(
                f"Options-aware PPO training failed: {exc}"
            ) from exc
