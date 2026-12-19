"""Management command to log regime-routed v2 paper signals and evaluate due outcomes."""

import fcntl
from django.core.management.base import BaseCommand, CommandError

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.options_aware.v2_paper_trader import (
    CHOPPY_ENGINES,
    DEFAULT_SESSION_MODE,
    DEFAULT_TIMEFRAME,
    REGIME_POLICIES,
    SESSION_MODES,
    sync_paper_trading_signals,
)


class Command(BaseCommand):
    help = (
        "Log regime-routed v2 paper-trading signals (RLPrediction, with automatic "
        "backfill of missed completed bars) and evaluate outcomes (RLPredictionOutcome). "
        "Manual / simulation only."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--timeframe",
            default=DEFAULT_TIMEFRAME,
            choices=("15m", "1h", "1d"),
            help="Candle timeframe (default: 1h).",
        )
        parser.add_argument(
            "--regime-policy",
            default="auto_symbol",
            choices=REGIME_POLICIES,
            help="Regime routing mode (default: auto_symbol).",
        )
        parser.add_argument(
            "--choppy-engine",
            default="specialists",
            choices=CHOPPY_ENGINES,
            help="Choppy/neutral signal engine (default: specialists).",
        )
        parser.add_argument(
            "--session-mode",
            default=DEFAULT_SESSION_MODE,
            choices=SESSION_MODES,
            help="Session carry rule (default: nse_hybrid — stock LONG & BANKNIFTY both overnight).",
        )
        parser.add_argument(
            "--symbol",
            default="ALL",
            help="Single symbol or ALL (default: ALL).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Persist signals and evaluate outcomes in the rl database.",
        )

    def handle(self, *args, **options):
        lock_path = "/tmp/isoquant_v2_paper_sync.lock"
        sym_arg = str(options["symbol"]).upper().strip()
        if sym_arg == "ALL":
            symbols = list(SUPPORTED_SYMBOLS)
        elif sym_arg in SUPPORTED_SYMBOLS:
            symbols = [sym_arg]
        else:
            raise CommandError(f"Unsupported symbol: {sym_arg}")

        with open(lock_path, "w") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.stdout.write(self.style.WARNING("Another v2 paper-signal sync is already running; skipping."))
                return

            result = sync_paper_trading_signals(
                timeframe=options["timeframe"],
                regime_policy=options["regime_policy"],
                choppy_engine=options["choppy_engine"],
                session_mode=options["session_mode"],
                symbols=symbols,
                apply=bool(options["apply"]),
            )
            mode_str = "APPLY" if result["applied"] else "DRY-RUN"
            self.stdout.write(
                self.style.SUCCESS(
                    f"[{mode_str}] tf={result['timeframe']} policy={result['regime_policy']} "
                    f"session={result['session_mode']} logged={result['signals_logged']} "
                    f"(backfilled={result['signals_backfilled']}) skipped={result['signals_already_logged']} "
                    f"evaluated={result['outcomes_evaluated']}"
                )
            )
