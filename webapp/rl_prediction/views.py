
import logging
import fcntl
import subprocess
import sys
from pathlib import Path

from django.conf import settings
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from .data.futures_repository import SUPPORTED_SYMBOLS
from .features import FIVE_MINUTE_TIMEFRAME, SUPPORTED_TIMEFRAMES, extract_features
from .models import RLTrainingRun
from .options_aware.v2_environment import TRADING_MODES
from .options_aware.v2_adaptive_learner import (
    compute_multi_timeframe_accuracy_matrix,
    get_adaptive_brain_diagnostics,
    load_cached_mtf_accuracy,
    run_causal_walkforward_and_train,
)
from .options_aware.v2_paper_trader import (
    CHOPPY_ENGINES,
    DEFAULT_REGIME_POLICY,
    DEFAULT_SESSION_MODE,
    DEFAULT_TIMEFRAME as PAPER_DEFAULT_TIMEFRAME,
    REGIME_POLICIES,
    SESSION_MODES,
    build_paper_trading_board,
    export_paper_trades_csv,
    sync_paper_trading_signals,
)
from .options_aware.v2_predictor import predict_live_v2_signal, select_latest_v2_run

logger = logging.getLogger(__name__)


@never_cache
def dashboard(request):
    """Render the independent RL Prediction Agent dashboard."""
    return render(
        request,
        "rl_prediction/dashboard.html",
        {
            "supported_symbols": sorted(SUPPORTED_SYMBOLS),
            "timeframe": FIVE_MINUTE_TIMEFRAME,
        },
    )


@require_GET
@never_cache
def feature_api(request):
    """Return read-only market features for the selected instrument."""

    symbol = request.GET.get("symbol", "BANKNIFTY").upper().strip()
    timeframe = request.GET.get(
        "timeframe",
        FIVE_MINUTE_TIMEFRAME,
    ).strip()

    if symbol not in SUPPORTED_SYMBOLS:
        return JsonResponse(
            {
                "status": "error",
                "error": f"Unsupported instrument: {symbol}",
                "supported_symbols": sorted(SUPPORTED_SYMBOLS),
            },
            status=400,
        )

    if timeframe not in SUPPORTED_TIMEFRAMES:
        return JsonResponse(
            {
                "status": "error",
                "error": f"Unsupported timeframe. Choose one of: {', '.join(SUPPORTED_TIMEFRAMES)}.",
                "supported_timeframes": list(SUPPORTED_TIMEFRAMES),
            },
            status=400,
        )

    try:
        result = extract_features(
            symbol=symbol,
            timeframe=timeframe,
        )

        features = result["features"]
        events = result["events"]

        # Feature availability is not the same as prediction availability.
        futures_available = features.get("futures_status") == "available"

        response_status = "ok" if futures_available else "warning"

        return JsonResponse(
            {
                "status": response_status,
                "prediction_status": "not_generated",
                "message": (
                    "Market features extracted. No prediction has been generated."
                ),
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": timezone.now().isoformat(),
                "features": features,
                "events": events,
            }
        )

    except ValueError as exc:
        return JsonResponse(
            {
                "status": "error",
                "error": str(exc),
                "symbol": symbol,
                "timeframe": timeframe,
            },
            status=400,
        )

    except Exception:
        logger.exception(
            "RL Prediction feature extraction failed for %s (%s)",
            symbol,
            timeframe,
        )

        return JsonResponse(
            {
                "status": "error",
                "error": "Feature extraction failed. Check the Django server log.",
                "symbol": symbol,
                "timeframe": timeframe,
            },
            status=500,
        )


REFRESH_LOCK_PATH = Path("/tmp/isoquant_prediction_refresh.lock")
REFRESH_LOG_PATH = Path(settings.BASE_DIR) / "logs" / "rl_prediction_refresh.log"


def _prediction_refresh_running():
    if not REFRESH_LOCK_PATH.exists():
        return False

    with REFRESH_LOCK_PATH.open("a+") as lock_file:
        try:
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            return True
        else:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            return False


@require_POST
@never_cache
def refresh_data_api(request):
    """Start the shared RL Prediction refresh command in the background."""
    if _prediction_refresh_running():
        return JsonResponse({
            "status": "running",
            "message": "An RL Prediction refresh is already running.",
        }, status=202)

    try:
        REFRESH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        with REFRESH_LOG_PATH.open("a") as log_file:
            subprocess.Popen(
                [
                    sys.executable,
                    str(Path(settings.BASE_DIR) / "webapp" / "manage.py"),
                    "refresh_prediction_data",
                    "--apply",
                ],
                cwd=str(Path(settings.BASE_DIR) / "webapp"),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )

        return JsonResponse({
            "status": "started",
            "message": "RL Prediction market-data refresh started.",
        }, status=202)

    except Exception:
        logger.exception("Could not start RL Prediction data refresh.")
        return JsonResponse({
            "status": "error",
            "error": "Could not start refresh. Check the Django server log.",
        }, status=500)


@require_GET
@never_cache
def refresh_status_api(request):
    """Report whether the shared RL Prediction refresh command is running."""
    return JsonResponse({
        "status": "running" if _prediction_refresh_running() else "idle",
        "log_file": str(REFRESH_LOG_PATH),
    })


# PPO training uses a separate lock and log from market-data refresh.
TRAINING_LOCK_PATH = Path("/tmp/isoquant_rl_training.lock")
OPTIONS_AWARE_LOCK_PATH = Path("/tmp/isoquant_options_aware_training.lock")
TRAINING_LOG_PATH = Path(settings.BASE_DIR) / "logs" / "rl_prediction_training.log"


def _is_locked(path):
    if not path.exists():
        return False
    with path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return False


def _training_running():
    return _is_locked(TRAINING_LOCK_PATH) or _is_locked(OPTIONS_AWARE_LOCK_PATH)


@require_POST
@never_cache
def start_training_api(request):
    """Launch one protected PPO training process."""
    symbol = request.POST.get("symbol", "BANKNIFTY").upper().strip()
    timeframe = request.POST.get("timeframe", "1h").strip()
    mode = request.POST.get("mode", "long_only").strip()
    try:
        timesteps = int(request.POST.get("timesteps", "50000"))
    except (TypeError, ValueError):
        timesteps = -1

    if symbol not in SUPPORTED_SYMBOLS or timeframe not in SUPPORTED_TIMEFRAMES or mode not in TRADING_MODES:
        return JsonResponse({"status": "error", "error": "Unsupported symbol, timeframe, or mode."}, status=400)
    if not 1_000 <= timesteps <= 250_000:
        return JsonResponse({"status": "error", "error": "Timesteps must be between 1,000 and 250,000."}, status=400)
    if _training_running():
        return JsonResponse({"status": "running", "message": "Another PPO training process is already running."}, status=409)

    try:
        TRAINING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        webapp_dir = Path(settings.BASE_DIR) / "webapp"
        with TRAINING_LOG_PATH.open("a") as log_file:
            subprocess.Popen(
                [
                    sys.executable, str(webapp_dir / "manage.py"),
                    "train_options_aware_v2_agent",
                    "--symbol", symbol, "--timeframe", timeframe,
                    "--mode", mode, "--timesteps", str(timesteps),
                ],
                cwd=str(webapp_dir), stdin=subprocess.DEVNULL,
                stdout=log_file, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        return JsonResponse({
            "status": "started", "symbol": symbol, "timeframe": timeframe, "mode": mode,
            "message": f"v2 PPO training started for {symbol} ({timeframe}, {mode}, {timesteps:,} steps).",
        }, status=202)

    except Exception:
        logger.exception("Could not start RL PPO training.")
        return JsonResponse(
            {
                "status": "error",
                "error": "Could not start training. Check the Django server log.",
            },
            status=500,
        )


@require_GET
@never_cache
def training_status_api(request):
    """Return the active training run or the latest run for the selection."""
    symbol = request.GET.get("symbol", "BANKNIFTY").upper().strip()
    timeframe = request.GET.get("timeframe", "1h").strip()
    mode = request.GET.get("mode", "long_only").strip()
    if symbol not in SUPPORTED_SYMBOLS or timeframe not in SUPPORTED_TIMEFRAMES or mode not in TRADING_MODES:
        return JsonResponse({"status": "error", "error": "Unsupported instrument, timeframe, or mode."}, status=400)

    running = _training_running()
    run = RLTrainingRun.objects.using("rl").filter(algorithm="PPO_OPTIONS_AWARE_V2", status="RUNNING").order_by("-started_at").first() if running else None
    if run is None:
        run = select_latest_v2_run(symbol, timeframe=timeframe, mode=mode)
    if run is None:
        run = RLTrainingRun.objects.using("rl").filter(metrics__symbol=symbol, metrics__timeframe=timeframe).order_by("-started_at").first()

    if run is None:
        return JsonResponse({
            "status": "starting" if running else "idle",
            "symbol": symbol,
            "timeframe": timeframe,
            "message": (
                "Training process is starting."
                if running else "No training run found for this selection."
            ),
        })

    run_status = run.status
    if run_status == "RUNNING" and not running:
        run_status = "INTERRUPTED"

    metrics = run.metrics or {}

    return JsonResponse({
        "status": run_status.lower(),
        "run_id": run.run_id,
        "algorithm": run.algorithm,
        "symbol": metrics.get("symbol"),
        "timeframe": metrics.get("timeframe"),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "training_samples": run.training_samples,
        "reward_total": run.reward_total,
        "progress": metrics.get("progress", {}),
        "mode": metrics.get("mode"),
        "validation": metrics.get("validation", {}),
        "feature_importance": metrics.get("feature_importance", {}),
        "error": metrics.get("error"),
        "artifact_path": run.artifact_path,
    })


@require_GET
@never_cache
def predict_api(request):
    """Return read-only live v2 paper-trading signal and indicator context."""
    symbol = request.GET.get("symbol", "BANKNIFTY").upper().strip()
    timeframe = request.GET.get("timeframe", "1h").strip()
    mode = request.GET.get("mode", "long_only").strip()
    try:
        return JsonResponse(predict_live_v2_signal(symbol=symbol, timeframe=timeframe, mode=mode))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("v2 live prediction failed for %s (%s, %s)", symbol, timeframe, mode)
        return JsonResponse({"status": "error", "error": "Live prediction failed. Check server log."}, status=500)


@never_cache
def paper_trading_dashboard(request):
    """Render the dedicated adaptive & regime-routed v2 Live Paper-Trading & Next-Action page."""
    return render(
        request,
        "rl_prediction/paper_trading.html",
        {
            "supported_symbols": sorted(SUPPORTED_SYMBOLS),
            "default_timeframe": PAPER_DEFAULT_TIMEFRAME,
            "default_regime_policy": DEFAULT_REGIME_POLICY,
            "default_session_mode": DEFAULT_SESSION_MODE,
            "regime_policies": REGIME_POLICIES,
            "choppy_engines": CHOPPY_ENGINES,
            "session_modes": SESSION_MODES,
        },
    )


@require_GET
@never_cache
def paper_trading_board_api(request):
    """Return read-only adaptive/regime-routed signals, NEXT ACTION guidance, and paper accuracy stats."""
    timeframe = request.GET.get("timeframe", PAPER_DEFAULT_TIMEFRAME).strip()
    regime_policy = request.GET.get("regime_policy", DEFAULT_REGIME_POLICY).strip()
    choppy_engine = request.GET.get("choppy_engine", "specialists").strip()
    session_mode = request.GET.get("session_mode", DEFAULT_SESSION_MODE).strip()
    if timeframe not in ("15m", "1h", "1d"):
        return JsonResponse({"status": "error", "error": "Unsupported paper-trading timeframe."}, status=400)
    try:
        payload = build_paper_trading_board(
            timeframe=timeframe,
            regime_policy=regime_policy,
            choppy_engine=choppy_engine,
            session_mode=session_mode,
        )
        return JsonResponse(payload)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Paper-trading board failed (%s, %s, %s, %s)", timeframe, regime_policy, choppy_engine, session_mode)
        return JsonResponse({"status": "error", "error": "Paper-trading board failed. Check server log."}, status=500)


@require_POST
@never_cache
def paper_trading_sync_api(request):
    """Log latest/missed completed signals to RLPrediction, evaluate due outcomes, and auto-retrain brain."""
    timeframe = request.POST.get("timeframe", PAPER_DEFAULT_TIMEFRAME).strip()
    regime_policy = request.POST.get("regime_policy", DEFAULT_REGIME_POLICY).strip()
    choppy_engine = request.POST.get("choppy_engine", "specialists").strip()
    session_mode = request.POST.get("session_mode", DEFAULT_SESSION_MODE).strip()
    if timeframe not in ("15m", "1h", "1d"):
        return JsonResponse({"status": "error", "error": "Unsupported paper-trading timeframe."}, status=400)
    try:
        result = sync_paper_trading_signals(
            timeframe=timeframe,
            regime_policy=regime_policy,
            choppy_engine=choppy_engine,
            session_mode=session_mode,
            apply=True,
        )
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Paper-trading sync failed (%s, %s, %s, %s)", timeframe, regime_policy, choppy_engine, session_mode)
        return JsonResponse({"status": "error", "error": "Paper-trading sync failed. Check server log."}, status=500)


@require_POST
@never_cache
def paper_trading_retrain_brain_api(request):
    """Retrain the Autonomous Adaptive Bayesian Brain and refresh 5m/15m/1h/1d accuracy matrix."""
    timeframe = request.POST.get("timeframe", PAPER_DEFAULT_TIMEFRAME).strip()
    refresh_mtf = request.POST.get("refresh_mtf", "1").strip() != "0"
    if timeframe not in ("15m", "1h", "1d"):
        return JsonResponse({"status": "error", "error": "Unsupported paper-trading timeframe."}, status=400)
    try:
        wf = run_causal_walkforward_and_train(timeframe=timeframe, save=True)
        mtf = compute_multi_timeframe_accuracy_matrix(save=True) if refresh_mtf else load_cached_mtf_accuracy()
        return JsonResponse(
            {
                "status": "ok",
                "walkforward": wf,
                "mtf_accuracy": mtf,
                "brain": get_adaptive_brain_diagnostics(timeframe=timeframe),
            }
        )
    except Exception:
        logger.exception("Adaptive brain retrain failed (%s)", timeframe)
        return JsonResponse({"status": "error", "error": "Brain retrain failed. Check server log."}, status=500)


@require_GET
@never_cache
def paper_trading_timeframe_accuracy_api(request):
    """Return cached (or freshly computed) 5m/15m/1h/1d per-scrip causal accuracy leaderboard."""
    force = request.GET.get("refresh", "0").strip() == "1"
    try:
        mtf = None if force else load_cached_mtf_accuracy()
        if mtf is None:
            mtf = compute_multi_timeframe_accuracy_matrix(save=True)
        return JsonResponse(mtf)
    except Exception:
        logger.exception("Multi-timeframe accuracy evaluation failed")
        return JsonResponse({"status": "error", "error": "Timeframe accuracy failed. Check server log."}, status=500)


@require_GET
@never_cache
def paper_trading_export_csv_api(request):
    """Download all logged paper signals and outcomes from isoquant_rl as CSV."""
    timeframe = request.GET.get("timeframe", PAPER_DEFAULT_TIMEFRAME).strip()
    if timeframe not in ("15m", "1h", "1d"):
        return JsonResponse({"status": "error", "error": "Unsupported paper-trading timeframe."}, status=400)
    csv_body = export_paper_trades_csv(timeframe=timeframe)
    resp = HttpResponse(csv_body, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="v2_paper_trades_{timeframe}.csv"'
    return resp
