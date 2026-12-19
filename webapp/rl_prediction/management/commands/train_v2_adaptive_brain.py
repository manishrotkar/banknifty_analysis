"""Management command to train/update the v2 Autonomous Adaptive Brain and MTF Accuracy Matrix."""

import fcntl

from django.core.management.base import BaseCommand, CommandError

from rl_prediction.options_aware.v2_adaptive_learner import (
    compute_multi_timeframe_accuracy_matrix,
    run_causal_walkforward_and_train,
)


class Command(BaseCommand):
    help = (
        "Run strictly causal walk-forward training on all evaluated v2 paper outcomes "
        "and refresh the 5m/15m/1h/1d per-scrip accuracy leaderboard."
    )

    def add_arguments(self, parser):
        parser.add_argument("--timeframe", default="1h", choices=["15m", "1h", "1d"])
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Persist updated brain weights & MTF accuracy matrix to SQLite.",
        )
        parser.add_argument(
            "--skip-mtf",
            action="store_true",
            help="Skip the 5m/15m/1h/1d per-scrip accuracy recomputation.",
        )

    def handle(self, *args, **options):
        lock_path = "/tmp/isoquant_v2_adaptive_brain.lock"
        with open(lock_path, "w") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise CommandError("Adaptive brain training is already running.")

            tf = options["timeframe"]
            apply_flag = bool(options["apply"])
            res = run_causal_walkforward_and_train(timeframe=tf, save=apply_flag)
            self.stdout.write(
                f"Adaptive Brain ({tf}, save={apply_flag}): replayed={res['total_bars_replayed']} bars | "
                f"Old Net={res['baseline_net_pct']:+.3f}% ({res['baseline_hit_rate_pct']}%) -> "
                f"Adaptive Net={res['adaptive_net_pct']:+.3f}% ({res['adaptive_hit_rate_pct']}%, "
                f"improvement={res['improvement_net_pct']:+.3f}%)"
            )
            self.stdout.write(f"Learned Group Weights: {res['group_weights_pct']}")

            if not options["skip_mtf"]:
                mtf = compute_multi_timeframe_accuracy_matrix(save=apply_flag)
                self.stdout.write(
                    f"MTF Accuracy Matrix ({mtf['updated_at_ist']}): "
                    f"overall_best={mtf['overall_best_timeframe']}"
                )
