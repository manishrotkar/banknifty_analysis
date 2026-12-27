"""Dedicated Views & JSON APIs for the isolated Option Strategy Backtesting Suite (`/option-backtesting/`)."""

import json
import logging

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from .backtesting_engine import ALLOWED_SYMBOLS
from .backtesting_store import get_backtest_storage_info, list_backtest_runs
from .option_backtesting_engine import (
    OPTION_CATALOG,
    compare_option_adjustments,
    get_live_major_sr_levels,
    optimize_option_strategies,
    run_option_backtest,
)

logger = logging.getLogger(__name__)


def _body(request) -> dict:
    if request.content_type and "application/json" in request.content_type:
        return json.loads(request.body.decode("utf-8") or "{}")
    return request.POST.dict()


def _parse_list(val, default):
    if isinstance(val, list):
        return [x for x in val if str(x).strip()] or list(default)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return list(default)
        if s.startswith("["):
            try:
                p = json.loads(s)
                if isinstance(p, list):
                    return p or list(default)
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in s.split(",") if x.strip()] or list(default)
    return list(default)


def _common_kwargs(b: dict) -> dict:
    return {
        "symbol": str(b.get("symbol") or "BANKNIFTY").upper().strip(),
        "mode": str(b.get("mode") or "intraday").strip().lower(),
        "strategy": str(b.get("strategy") or "short_strangle").strip(),
        "adjustment": str(b.get("adjustment") or "none").strip(),
        "horizon": str(b.get("horizon") or "3m").strip(),
        "entry_time": str(b.get("entry_time") or "09:40").strip(),
        "exit_time": str(b.get("exit_time") or "15:25").strip(),
        "positional_hold_days": int(b.get("positional_hold_days", 5)),
        "otm_steps": int(b.get("otm_steps", 2)),
        "wing_steps": int(b.get("wing_steps", 2)),
        "strike_mode": str(b.get("strike_mode") or "steps").strip().lower(),
        "short_sd_mult": float(b.get("short_sd_mult", 1.0)),
        "wing_sd_mult": float(b.get("wing_sd_mult", 2.0)),
        "sl_pct": float(b.get("sl_pct", 30.0)),
        "target_pct": float(b.get("target_pct", 50.0)),
        "leg_sl_pct": float(b.get("leg_sl_pct", 35.0)),
        "breach_pct": float(b.get("breach_pct", 0.85)),
        "entry_filter": str(b.get("entry_filter") or "none").strip(),
        "adx_max": float(b.get("adx_max", 22.0)),
        "rsi_band": float(b.get("rsi_band", 15.0)),
        "open_range_max": float(b.get("open_range_max", 0.70)),
        "min_iv_pct": float(b.get("min_iv_pct", 13.0)),
        "max_iv_pct": float(b.get("max_iv_pct", 22.0)),
        "min_adx_trend": float(b.get("min_adx_trend", 20.0)),
        "target_delta": float(b.get("target_delta", 0.55)),
        "trail_sl_pct": float(b.get("trail_sl_pct", 0.0)),
        "custom_level": float(b.get("custom_level", 0.0)),
        "pcr_low": float(b.get("pcr_low", 0.75)),
        "pcr_high": float(b.get("pcr_high", 1.25)),
        "use_kama_exit": str(b.get("use_kama_exit", "0")).lower() in ("1", "true", "yes", "on"),
        "cost_mode": str(b.get("cost_mode") or "pct").strip().lower(),
        "round_trip_cost_pct": float(b.get("round_trip_cost_pct", 0.35)),
        "brokerage_per_order_inr": float(b.get("brokerage_per_order_inr", 20.0)),
        "slippage_pts_per_leg": float(b.get("slippage_pts_per_leg", 2.0)),
        "capital_inr": float(b.get("capital_inr", 200000.0)),
        "lots": max(1, min(50, int(b.get("lots", 1)))),
        "start_date": (b.get("start_date") or "").strip() or None,
        "end_date": (b.get("end_date") or "").strip() or None,
    }


@never_cache
def option_backtesting_dashboard(request):
    """Render the dedicated Option Strategy Backtesting & Auto-Optimizer page (`/option-backtesting/`)."""
    return render(
        request,
        "chain/option_backtesting.html",
        {
            "supported_symbols": list(ALLOWED_SYMBOLS),
            "option_catalog_json": json.dumps(OPTION_CATALOG),
            "storage_info": get_backtest_storage_info(),
        },
    )


@require_POST
@never_cache
def option_backtesting_run_api(request):
    try:
        kwargs = _common_kwargs(_body(request))
        result = run_option_backtest(save=True, **kwargs)
        result["storage_info"] = get_backtest_storage_info()
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Option backtest run failed")
        return JsonResponse({"status": "error", "error": "Option backtest failed. Check server log."}, status=500)


@require_POST
@never_cache
def option_backtesting_compare_api(request):
    try:
        kwargs = _common_kwargs(_body(request))
        result = compare_option_adjustments(**kwargs)
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Option adjustment comparison failed")
        return JsonResponse({"status": "error", "error": "Adjustment comparison failed."}, status=500)


@require_POST
@never_cache
def option_backtesting_optimize_api(request):
    try:
        b = _body(request)
        pcr_raw = _parse_list(b.get("pcr_bands"), ["0.75-1.25", "0.85-1.15"])
        pcr_bands = []
        for item in pcr_raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pcr_bands.append((float(item[0]), float(item[1])))
            elif isinstance(item, str) and "-" in item:
                a, c = item.split("-", 1)
                pcr_bands.append((float(a.strip()), float(c.strip())))
        if not pcr_bands:
            pcr_bands = [(0.75, 1.25)]

        result = optimize_option_strategies(
            symbol=str(b.get("symbol") or "BANKNIFTY").upper().strip(),
            mode=str(b.get("mode") or "intraday").strip().lower(),
            horizon=str(b.get("horizon") or "3m").strip(),
            strategies=_parse_list(b.get("strategies"), [str(b.get("strategy") or "short_strangle")]),
            entry_times=_parse_list(b.get("entry_times"), [str(b.get("entry_time") or "09:40")]),
            exit_time=str(b.get("exit_time") or "15:25").strip(),
            positional_hold_days=int(b.get("positional_hold_days", 5)),
            adjustments=_parse_list(b.get("adjustments"), [str(b.get("adjustment") or "none")]),
            entry_filters=_parse_list(b.get("entry_filters"), [str(b.get("entry_filter") or "none")]),
            otm_steps_list=[int(x) for x in _parse_list(b.get("otm_steps_list"), ["1", "2", "3"])],
            wing_steps=int(b.get("wing_steps", 2)),
            strike_mode=str(b.get("strike_mode") or "steps").strip().lower(),
            short_sd_mult=float(b.get("short_sd_mult", 1.0)),
            wing_sd_mult=float(b.get("wing_sd_mult", 2.0)),
            sl_list=[float(x) for x in _parse_list(b.get("sl_list"), ["25", "35", "50"])],
            target_list=[float(x) for x in _parse_list(b.get("target_list"), ["40", "60", "0"])],
            leg_sl_pct=float(b.get("leg_sl_pct", 35.0)),
            breach_pct=float(b.get("breach_pct", 0.85)),
            adx_max_list=[float(x) for x in _parse_list(b.get("adx_max_list"), ["20", "26"])],
            min_iv_list=[float(x) for x in _parse_list(b.get("min_iv_list"), ["12", "16"])],
            max_iv_list=[float(x) for x in _parse_list(b.get("max_iv_list"), ["18", "24"])],
            target_delta_list=[float(x) for x in _parse_list(b.get("target_delta_list"), ["0.50", "0.65"])],
            trail_sl_pct=float(b.get("trail_sl_pct", 0.0)),
            min_adx_trend=float(b.get("min_adx_trend", 20.0)),
            custom_level=float(b.get("custom_level", 0.0)),
            use_kama_exit=str(b.get("use_kama_exit", "0")).lower() in ("1", "true", "yes", "on"),
            pcr_band_list=pcr_bands,
            cost_mode=str(b.get("cost_mode") or "pct").strip().lower(),
            round_trip_cost_pct=float(b.get("round_trip_cost_pct", 0.35)),
            brokerage_per_order_inr=float(b.get("brokerage_per_order_inr", 20.0)),
            slippage_pts_per_leg=float(b.get("slippage_pts_per_leg", 2.0)),
            capital_inr=float(b.get("capital_inr", 200000.0)),
            lots=max(1, min(50, int(b.get("lots", 1)))),
            start_date=(b.get("start_date") or "").strip() or None,
            end_date=(b.get("end_date") or "").strip() or None,
            top_k=max(1, min(20, int(b.get("top_k", 5)))),
            min_trades=max(1, min(50, int(b.get("min_trades", 3)))),
            max_evaluations=max(0, min(5000, int(b.get("max_evaluations", 0)))),
        )
        return JsonResponse(result)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Option optimizer failed")
        return JsonResponse({"status": "error", "error": "Option Auto-Optimizer failed. Check server log."}, status=500)


@require_GET
@never_cache
def option_backtesting_sr_levels_api(request):
    """Return live Major Support & Resistance levels (Daily Pivots + 5D/20D Swings + Options OI Walls)."""
    try:
        sym = str(request.GET.get("symbol") or "BANKNIFTY").upper().strip()
        return JsonResponse(get_live_major_sr_levels(sym))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("S/R levels fetch failed")
        return JsonResponse({"status": "error", "error": "Could not compute Major S/R levels."}, status=500)


@require_GET
@never_cache
def option_backtesting_history_api(request):
    """Return ONLY dedicated `option_suite` saved runs cleanly separated from old mixed runs."""
    try:
        all_runs = list_backtest_runs(limit=100)
        opt_runs = [r for r in all_runs if r.get("category") == "option_suite"][:30]
        return JsonResponse({"status": "ok", "storage_info": get_backtest_storage_info(), "runs": opt_runs})
    except Exception:
        logger.exception("Option backtest history failed")
        return JsonResponse({"status": "error", "error": "Could not load option backtest history."}, status=500)
