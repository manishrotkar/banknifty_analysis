"""Views and JSON/CSV APIs for the ISOQUANT Multi-Scenario Backtesting Suite."""

import json
import logging

from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from .backtesting_engine import (
    ALLOWED_SYMBOLS,
    BACKTEST_CATALOG,
    run_multi_scenario_backtest,
)
from .backtesting_store import (
    export_backtest_run_csv,
    get_backtest_run_detail,
    get_backtest_storage_info,
    list_backtest_runs,
)

logger = logging.getLogger(__name__)


@never_cache
def backtesting_dashboard(request):
    """Render the Multi-Scenario Backtesting Dashboard (`/backtesting/`)."""
    return render(
        request,
        "chain/backtesting.html",
        {
            "supported_symbols": list(ALLOWED_SYMBOLS),
            "catalog_json": json.dumps(BACKTEST_CATALOG),
            "storage_info": get_backtest_storage_info(),
        },
    )


@require_POST
@never_cache
def backtesting_run_api(request):
    """Run any of the 5 backtesting scenarios, store in isoquant_backtest, and return full report."""
    try:
        if request.content_type and "application/json" in request.content_type:
            body = json.loads(request.body.decode("utf-8") or "{}")
        else:
            body = request.POST.dict()

        per_scrip = body.get("per_scrip_strategies")
        if isinstance(per_scrip, str):
            per_scrip = json.loads(per_scrip) if per_scrip.strip() else {}

        result = run_multi_scenario_backtest(
            category=str(body.get("category") or "technical").strip(),
            strategy=str(body.get("strategy") or "supertrend").strip(),
            symbol=str(body.get("symbol") or "BANKNIFTY").upper().strip(),
            timeframe=str(body.get("timeframe") or "1h").strip(),
            horizon=str(body.get("horizon") or "1m").strip(),
            round_trip_cost_pct=float(body.get("round_trip_cost_pct", 0.14)),
            capital_inr=float(body.get("capital_inr", 200000.0)),
            adjustment=str(body.get("adjustment") or "none").strip(),
            sl_pct=float(body.get("sl_pct", 35.0)),
            target_pct=float(body.get("target_pct", 55.0)),
            breach_pct=float(body.get("breach_pct", 0.85)),
            intraday_eod_exit=str(body.get("intraday_eod_exit", "0")).lower() in ("1", "true", "yes", "on"),
            per_scrip_strategies=per_scrip if isinstance(per_scrip, dict) else {},
            start_date=(body.get("start_date") or "").strip() or None,
            end_date=(body.get("end_date") or "").strip() or None,
            save=True,
        )
        result["storage_info"] = get_backtest_storage_info()
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Backtest run failed")
        return JsonResponse({"status": "error", "error": "Backtest execution failed. Check server log."}, status=500)


@require_GET
@never_cache
def backtesting_history_api(request):
    """List saved backtest runs from `isoquant_backtest`."""
    try:
        limit = max(1, min(100, int(request.GET.get("limit", "30"))))
        return JsonResponse(
            {
                "status": "ok",
                "storage_info": get_backtest_storage_info(),
                "runs": list_backtest_runs(limit=limit),
            }
        )
    except Exception:
        logger.exception("Backtest history fetch failed")
        return JsonResponse({"status": "error", "error": "Could not load backtest history."}, status=500)


@require_GET
@never_cache
def backtesting_detail_api(request, run_id: int):
    """Return full details & trades of a previously saved backtest run."""
    detail = get_backtest_run_detail(run_id)
    if detail is None:
        return JsonResponse({"status": "error", "error": "Backtest run not found."}, status=404)
    return JsonResponse({"status": "ok", "run": detail})


@require_GET
@never_cache
def backtesting_export_csv_api(request, run_id: int):
    """Download a saved backtest report & trade log as CSV."""
    csv_body = export_backtest_run_csv(run_id)
    if csv_body is None:
        return JsonResponse({"status": "error", "error": "Backtest run not found."}, status=404)
    resp = HttpResponse(csv_body, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="isoquant_backtest_run_{run_id}.csv"'
    return resp
