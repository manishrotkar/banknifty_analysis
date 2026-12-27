"""Views and JSON/CSV APIs for the ISOQUANT Multi-Scenario Backtesting & Auto-Optimizer Suite."""

import json
import logging

from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from .backtesting_engine import (
    ALLOWED_SYMBOLS,
    BACKTEST_CATALOG,
    optimize_backtest_grid,
    run_multi_scenario_backtest,
)
from .backtesting_store import (
    export_backtest_run_csv,
    get_backtest_run_detail,
    get_backtest_storage_info,
    list_backtest_runs,
)

logger = logging.getLogger(__name__)


def _parse_body(request) -> dict:
    if request.content_type and "application/json" in request.content_type:
        return json.loads(request.body.decode("utf-8") or "{}")
    return request.POST.dict()


def _parse_json_field(val, default):
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return default
    return val if val is not None else default


def _parse_list_field(val, default):
    if isinstance(val, list):
        out = [str(x).strip() for x in val if str(x).strip()]
        return out or list(default)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return list(default)
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()] or list(default)
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in s.split(",") if x.strip()] or list(default)
    return list(default)


@never_cache
def backtesting_dashboard(request):
    """Render the Multi-Scenario Backtesting & Auto-Optimizer Dashboard (`/backtesting/`)."""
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
    """Run any of the 5 backtesting scenarios (with custom TF, KAMA/MFI exits, multi-indicator combos), store & return."""
    try:
        body = _parse_body(request)
        per_scrip = _parse_json_field(body.get("per_scrip_strategies"), {})
        ind_params = _parse_json_field(body.get("indicator_params"), {})
        combo_inds = _parse_json_field(body.get("combo_indicators"), [])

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
            exit_rule=str(body.get("exit_rule") or "signal_flip").strip(),
            indicator_params=ind_params if isinstance(ind_params, dict) else {},
            combo_indicators=combo_inds if isinstance(combo_inds, list) else [],
            combo_mode=str(body.get("combo_mode") or "all").strip(),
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


@require_POST
@never_cache
def backtesting_optimize_api(request):
    """Run automated multi-timeframe & parameter-range grid search and return Top-K best combinations."""
    try:
        body = _parse_body(request)
        timeframes = _parse_list_field(body.get("timeframes"), ["5m", "15m", "30m", "1h", "1d"])
        exit_rules = _parse_list_field(body.get("exit_rules"), ["signal_flip"])
        param_ranges = _parse_json_field(body.get("param_ranges"), {})
        base_params = _parse_json_field(body.get("base_params"), {})
        combo_inds = _parse_list_field(body.get("combo_indicators"), [])

        result = optimize_backtest_grid(
            category=str(body.get("category") or "technical").strip(),
            strategy=str(body.get("strategy") or "ma_crossover").strip(),
            symbol=str(body.get("symbol") or "BANKNIFTY").upper().strip(),
            timeframes=timeframes if isinstance(timeframes, list) else ["15m", "1h"],
            horizon=str(body.get("horizon") or "3m").strip(),
            round_trip_cost_pct=float(body.get("round_trip_cost_pct", 0.11)),
            capital_inr=float(body.get("capital_inr", 200000.0)),
            intraday_eod_exit=str(body.get("intraday_eod_exit", "0")).lower() in ("1", "true", "yes", "on"),
            exit_rules=exit_rules if isinstance(exit_rules, list) else ["signal_flip"],
            combo_indicators=combo_inds if isinstance(combo_inds, list) else [],
            combo_mode=str(body.get("combo_mode") or "all").strip(),
            param_ranges=param_ranges if isinstance(param_ranges, dict) else {},
            base_params=base_params if isinstance(base_params, dict) else {},
            start_date=(body.get("start_date") or "").strip() or None,
            end_date=(body.get("end_date") or "").strip() or None,
            top_k=max(1, min(20, int(body.get("top_k", 5)))),
            min_trades=max(1, min(50, int(body.get("min_trades", 3)))),
        )
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Backtest optimizer failed")
        return JsonResponse({"status": "error", "error": "Auto-Optimizer failed. Check server log."}, status=500)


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
