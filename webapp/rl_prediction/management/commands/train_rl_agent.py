import fcntl
import os
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.historical_dataset import SUPPORTED_TIMEFRAMES
from rl_prediction.trainer import train_symbol_timeframe


DEFAULT_TIMESTEPS = {
    "5m": 50_000,
    "15m": 30_000,
    "1h": 15_000,
    "1d": 5_000,
}


class Command(BaseCommand):
    help = "Train one RL Prediction PPO model using historical paper-trading data."

    def add_arguments(self, parser):
        parser.add_argument("--symbol", required=True)
        parser.add_argument("--timeframe", required=True)
        parser.add_argument("--timesteps", type=int)

    def handle(self, *args, **options):
        symbol = options["symbol"].upper().strip()
        timeframe = options["timeframe"].strip()

        if symbol not in SUPPORTED_SYMBOLS:
            raise CommandError(f"Unsupported symbol: {symbol}")

        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise CommandError(f"Unsupported timeframe: {timeframe}")

        timesteps = options["timesteps"]
        if timesteps is None:
            timesteps = DEFAULT_TIMESTEPS[timeframe]

        if timesteps < 1_000:
            raise CommandError("Timesteps must be at least 1000.")

        lock_path = Path("/tmp/isoquant_rl_training.lock")
        inherited_fd = os.environ.get("ISOQUANT_RL_TRAINING_LOCK_FD")
        lock_file = None

        try:
            if inherited_fd is not None:
                lock_fd = int(inherited_fd)
                os.fstat(lock_fd)
                # Reuse the lock inherited from the dashboard launcher.
                fcntl.flock(
                    lock_fd,
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            else:
                lock_file = lock_path.open("a+")
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
        except (OSError, ValueError, BlockingIOError) as exc:
            if lock_file is not None:
                lock_file.close()
            raise CommandError(
                "Another PPO training process is already running, "
                "or the inherited training lock is invalid."
            ) from exc

        try:
            self.stdout.write(
                self.style.NOTICE(
                    f"Starting PPO training: {symbol} {timeframe}, "
                    f"{timesteps:,} timesteps"
                )
            )

            result = train_symbol_timeframe(
                symbol=symbol,
                timeframe=timeframe,
                total_timesteps=timesteps,
            )

            self.stdout.write(
                self.style.SUCCESS(
                    f"Training completed: {result['run_id']} "
                    f"| artifact: {result['artifact_path']}"
                )
            )
        except Exception as exc:
            raise CommandError(f"Training failed: {exc}") from exc
        finally:
            if lock_file is not None:
                lock_file.close()
