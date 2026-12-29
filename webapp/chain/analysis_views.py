"""Broad-Based 5-Second Market Scenario Overview Dashboard & Live Summary API."""

from datetime import date, datetime
import logging
import threading
import time
from zoneinfo import ZoneInfo

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from .analysis_service import get_analysis_snapshot

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
_OVERVIEW_CACHE_LOCK = threading.Lock()
_OVERVIEW_CACHE: dict = {"ts": 0.0, "payload": None}
_OVERVIEW_CACHE_TTL_SEC = 60.0


def overview_dashboard(request: HttpRequest) -> HttpResponse:
    """Render the 5-Second Broad-Based BANKNIFTY + 11 Banking Stocks Market Overview."""
    try:
        analysis = get_analysis_snapshot()
        error_message = None

        if analysis and analysis.get("futures"):
            futures = analysis["futures"]
            today = date.today()
            valid_contracts = []
            for contract in futures.get("contracts", []):
                expiry_text = contract.get("expiry_date")
                if not expiry_text:
                    continue
                try:
                    expiry = date.fromisoformat(expiry_text)
                except (TypeError, ValueError):
                    continue
                if expiry >= today:
                    valid_contracts.append(contract)
            valid_contracts.sort(key=lambda c: c["expiry_date"])
            futures["contracts"] = valid_contracts[:3]
            futures["contract_count"] = len(futures["contracts"])
    except Exception:
        analysis = None
        error_message = "Stored snapshot could not be loaded; live API widgets will still load."

    return render(
        request,
        "chain/overview.html",
        {
            "analysis": analysis,
            "analysis_error": error_message,
        },
    )


@require_GET
@never_cache
def overview_summary_api(request: HttpRequest) -> JsonResponse:
    """Return a single unified 5-second market picture across BANKNIFTY + 11 banking stocks."""
    force_refresh = str(request.GET.get("force") or "").strip().lower() in ("1", "true", "yes")
    now_t = time.monotonic()
    if not force_refresh:
        with _OVERVIEW_CACHE_LOCK:
            if _OVERVIEW_CACHE["payload"] is not None and (now_t - _OVERVIEW_CACHE["ts"]) <= _OVERVIEW_CACHE_TTL_SEC:
                return JsonResponse(_OVERVIEW_CACHE["payload"])

    from chain.advanced_strategy_engine import (
        get_nse_fii_dii_payload,
        get_stocks_overview_payload,
        get_straddle_strangle_payload,
    )
    from chain.option_backtesting_engine import compute_all_symbols_daily_sd, compute_symbol_correlation_matrix
    from rl_prediction.options_aware.v2_adaptive_learner import get_adaptive_brain_diagnostics
    from rl_prediction.options_aware.v2_paper_trader import build_paper_trading_board

    stocks_data = {}
    try:
        stocks_data = get_stocks_overview_payload()
    except Exception:
        logger.exception("Overview stocks payload failed")

    fii_data = {}
    try:
        fii_data = get_nse_fii_dii_payload(force_refresh=False)
    except Exception:
        logger.exception("Overview FII/DII payload failed")

    straddle_data = {}
    try:
        straddle_data = get_straddle_strangle_payload("BANKNIFTY", expiry=None, days=1)
    except Exception:
        logger.exception("Overview straddle payload failed")

    paper_board = {}
    try:
        paper_board = build_paper_trading_board(timeframe="1h", regime_policy="adaptive_brain")
    except Exception:
        logger.exception("Overview adaptive paper board failed")

    brain_diag = {}
    try:
        brain_diag = get_adaptive_brain_diagnostics(timeframe="1h")
    except Exception:
        logger.exception("Overview brain diag failed")

    raw_rows = stocks_data.get("rows") or []
    rows = [
        {
            **r,
            "spot": r.get("ltp") if r.get("ltp") is not None else r.get("spot"),
            "change_pct": r.get("price_chg_pct") if r.get("price_chg_pct") is not None else r.get("change_pct"),
            "oi_buildup": r.get("fut_buildup") or r.get("oi_buildup") or "",
        }
        for r in raw_rows
    ]
    adv = sum(1 for r in rows if float(r.get("change_pct") or 0.0) > 0.0)
    dec = sum(1 for r in rows if float(r.get("change_pct") or 0.0) < 0.0)
    unch = len(rows) - adv - dec
    avg_chg = round(sum(float(r.get("change_pct") or 0.0) for r in rows) / max(1, len(rows)), 2) if rows else 0.0
    bn_row = next((r for r in rows if r.get("symbol") == "BANKNIFTY"), None)

    # Synthesize instant 5-second market verdict
    bn_chg = float((bn_row or {}).get("change_pct") or 0.0)
    bn_pcr = float((bn_row or {}).get("pcr_oi") or 1.0)
    if adv >= 8 and bn_chg >= 0.35:
        mood, mood_tone = "BROAD BULLISH TREND", "bull"
    elif dec >= 8 and bn_chg <= -0.35:
        mood, mood_tone = "BROAD BEARISH PRESSURE", "bear"
    elif abs(bn_chg) < 0.25 and 4 <= adv <= 7:
        mood, mood_tone = "RANGE-BOUND / THETA DECAY DAY", "neutral"
    else:
        mood, mood_tone = "MIXED / SELECTIVE ROTATION", "neutral"

    # Extract FII/DII cash summary
    fii_cash = next((c for c in (fii_data.get("cash") or []) if "FII" in str(c.get("category", "")).upper()), None)
    dii_cash = next((c for c in (fii_data.get("cash") or []) if "DII" in str(c.get("category", "")).upper()), None)
    top_delivery = sorted(
        fii_data.get("delivery") or [],
        key=lambda x: float(x.get("delivery_pct") or 0.0),
        reverse=True,
    )[:6]

    # Actionable Adaptive Brain triggers
    actionable = [
        {
            "symbol": r["symbol"],
            "action": (r.get("next_action") or {}).get("label"),
            "tone": (r.get("next_action") or {}).get("tone"),
            "prev_position": r.get("prev_position"),
            "target_signal": r.get("target_signal"),
            "live_price": r.get("live_price"),
            "sl": r.get("suggested_stop_loss"),
            "ev": (r.get("adaptive") or {}).get("expected_ev_pct"),
            "reason": r.get("decision_reason"),
        }
        for r in (paper_board.get("rows") or [])
        if r.get("status") == "ok" and (r.get("next_action") or {}).get("urgency") in ("action", "hold")
    ]

    # Compute Daily Intraday ±1σ / ±2σ / ±3σ Bands (Dhan 20-Session Rolling SD + IV SD) for all 12 scrips
    intraday_sd = {"banknifty": None, "rows": []}
    try:
        rows_by_sym = {r.get("symbol"): r for r in rows if r.get("symbol")}
        ro_dte = (paper_board.get("expiry_rollover") or {}).get("days_to_expiry")
        intraday_sd = compute_all_symbols_daily_sd(rows_by_symbol=rows_by_sym, dte_days=ro_dte)
    except Exception:
        logger.exception("Overview intraday SD calculation failed")

    # Compute 12×12 Return Correlation Matrix (BANKNIFTY + 11 banking stocks)
    correlation_matrix = {"available": False, "symbols": [], "matrix_60d": {}, "matrix_20d": {}, "strongest_pairs": [], "banknifty_leaders": []}
    try:
        correlation_matrix = compute_symbol_correlation_matrix(window_long=60, window_short=20)
    except Exception:
        logger.exception("Overview correlation matrix failed")

    payload = {
        "status": "ok",
        "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "market_verdict": {
            "mood": mood,
            "tone": mood_tone,
            "advances": adv,
            "declines": dec,
            "unchanged": unch,
            "avg_change_pct": avg_chg,
            "banknifty": bn_row,
            "market_regime": paper_board.get("market_regime", "CHOPPY"),
        },
        "intraday_sd": intraday_sd,
        "correlation": correlation_matrix,
        "expiry_rollover": paper_board.get("expiry_rollover") or {},
        "institutional": {
            "fii_cash": fii_cash,
            "dii_cash": dii_cash,
            "top_delivery": top_delivery,
            "participant_oi": (fii_data.get("participant_oi") or [])[:4],
        },
        "banknifty_straddle": {
            "atm_strike": straddle_data.get("atm_strike"),
            "summary": (straddle_data.get("summary_rows") or [])[:3],
        },
        "adaptive_signals": {
            "counts": paper_board.get("counts") or {},
            "actionable_and_open": actionable,
            "group_weights_pct": brain_diag.get("group_weights_pct") or {},
            "overall_best_tf": ((brain_diag.get("mtf_accuracy") or {}).get("overall_best_timeframe")) or "1d",
        },
        "heatmap_rows": rows,
    }
    with _OVERVIEW_CACHE_LOCK:
        _OVERVIEW_CACHE["ts"] = time.monotonic()
        _OVERVIEW_CACHE["payload"] = payload
    return JsonResponse(payload)
