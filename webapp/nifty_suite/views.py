"""Views and read-only JSON APIs for the completely isolated NIFTY 50 Suite (`nifty` DB)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from typing import Any

from django.db import connections
from django.db.models import Count, Max, Min
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST
from zoneinfo import ZoneInfo

from nifty_suite.models import (
    NiftyAggregateCandle,
    NiftyBacktestRun,
    NiftyCandle1m,
    NiftyInstrument,
    NiftyOptionChainSummary,
    NiftyOptionSnapshot,
    NiftyPaperPosition,
    NiftyRefreshRun,
)
from nifty_suite.services.backtest_engine import (
    optimize_nifty_option_strategy,
    optimize_nifty_technical_strategy,
    run_nifty_option_backtest,
    run_nifty_technical_backtest,
)
from nifty_suite.services.collector import run_nifty_refresh
from nifty_suite.services.indicators import classify_vix_regime, compute_indicator_pack
from nifty_suite.services.rl_engine import (
    build_nifty_paper_board,
    compute_nifty_rl_agent_dashboard,
    get_nifty_training_status,
    predict_nifty_ppo,
    start_nifty_ppo_training_async,
)
from nifty_suite.services.strategy_engine import (
    close_nifty_paper_position,
    compute_payoff_analysis,
    get_nifty_paper_portfolio,
    get_strategy_analytics,
    open_nifty_paper_positions,
)

IST = ZoneInfo("Asia/Kolkata")


def _fmt_ist(dt: datetime | None) -> str:
    if dt is None:
        return ""
    return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")


def _get_active_instruments() -> dict[str, NiftyInstrument | None]:
    active = list(
        NiftyInstrument.objects.using("nifty")
        .filter(is_active=True)
        .order_by("role", "expiry_date")
    )
    by_role: dict[str, NiftyInstrument | None] = {
        "SPOT": None,
        "VIX": None,
        "FUT_CURRENT": None,
        "FUT_NEXT": None,
    }
    for inst in active:
        if inst.role in by_role and by_role[inst.role] is None:
            by_role[inst.role] = inst
    return by_role


def _latest_quote(inst: NiftyInstrument | None) -> dict[str, Any]:
    if inst is None:
        return {"available": False}
    last_two = list(
        NiftyCandle1m.objects.using("nifty")
        .filter(instrument=inst)
        .order_by("-timestamp")
        .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")[:2]
    )
    if not last_two:
        return {
            "available": False,
            "symbol": inst.fyers_symbol,
            "expiry_date": str(inst.expiry_date) if inst.expiry_date else None,
            "lot_size": inst.lot_size,
        }
    latest = last_two[0]
    latest_date_ist = latest["timestamp"].astimezone(IST).date()

    # Previous trading day close from 1d aggregate (fallback to day open)
    daily_bars = list(
        NiftyAggregateCandle.objects.using("nifty")
        .filter(instrument=inst, timeframe="1d")
        .order_by("-timestamp")
        .values("timestamp", "open", "high", "low", "close")[:2]
    )
    prev_close = None
    day_high = float(latest["high"])
    day_low = float(latest["low"])
    day_open = float(latest["open"])
    if daily_bars:
        cur_day = daily_bars[0]
        if cur_day["timestamp"].astimezone(IST).date() == latest_date_ist:
            day_open = float(cur_day["open"])
            day_high = float(cur_day["high"])
            day_low = float(cur_day["low"])
            if len(daily_bars) >= 2:
                prev_close = float(daily_bars[1]["close"])
        else:
            prev_close = float(cur_day["close"])

    ltp = float(latest["close"])
    ref_close = prev_close if prev_close else day_open
    chg = ltp - ref_close
    chg_pct = (chg / ref_close * 100.0) if ref_close else 0.0

    return {
        "available": True,
        "role": inst.role,
        "symbol": inst.fyers_symbol,
        "expiry_date": str(inst.expiry_date) if inst.expiry_date else None,
        "lot_size": inst.lot_size,
        "ltp": round(ltp, 2),
        "change": round(chg, 2),
        "change_pct": round(chg_pct, 2),
        "day_open": round(day_open, 2),
        "day_high": round(day_high, 2),
        "day_low": round(day_low, 2),
        "prev_close": round(ref_close, 2),
        "volume": int(latest["volume"] or 0),
        "oi": int(latest["open_interest"] or 0),
        "time_ist": _fmt_ist(latest["timestamp"]),
    }


def _fetch_series(inst: NiftyInstrument, tf: str, limit: int) -> list[dict[str, Any]]:
    limit = max(20, min(int(limit), 2000))
    if tf == "1m":
        qs = (
            NiftyCandle1m.objects.using("nifty")
            .filter(instrument=inst)
            .order_by("-timestamp")
            .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")[:limit]
        )
    else:
        qs = (
            NiftyAggregateCandle.objects.using("nifty")
            .filter(instrument=inst, timeframe=tf)
            .order_by("-timestamp")
            .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")[:limit]
        )
    rows = list(qs)
    rows.reverse()
    return [
        {
            "timestamp": r["timestamp"].isoformat(),
            "time_ist": _fmt_ist(r["timestamp"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": int(r["volume"] or 0),
            "oi": int(r["open_interest"] or 0),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# HTML Subpages (All Mirroring BankNifty Structure Under /nifty/)
# ---------------------------------------------------------------------------
@ensure_csrf_cookie
def nifty_overview_page(request):
    return render(request, "nifty_suite/overview.html", {"active_tab": "overview"})


@ensure_csrf_cookie
def nifty_futures_page(request):
    return render(request, "nifty_suite/futures.html", {"active_tab": "futures"})


@ensure_csrf_cookie
def nifty_options_page(request):
    return render(request, "nifty_suite/options.html", {"active_tab": "options"})


@ensure_csrf_cookie
def nifty_indicators_page(request):
    return render(request, "nifty_suite/indicators.html", {"active_tab": "indicators"})


@ensure_csrf_cookie
def nifty_data_centre_page(request):
    return render(request, "nifty_suite/data_centre.html", {"active_tab": "data_centre"})


def _render_phase_preview(request, tab: str, title: str, phase: str, description: str, features: list[str]):
    return render(
        request,
        "nifty_suite/phase_preview.html",
        {
            "active_tab": tab,
            "page_title": title,
            "phase_label": phase,
            "description": description,
            "features": features,
        },
    )


@ensure_csrf_cookie
def nifty_strategy_page(request):
    return render(request, "nifty_suite/strategy.html", {"active_tab": "strategy"})


@ensure_csrf_cookie
def nifty_backtesting_page(request):
    return render(request, "nifty_suite/backtesting.html", {"active_tab": "backtesting"})


@ensure_csrf_cookie
def nifty_option_backtesting_page(request):
    return render(request, "nifty_suite/option_backtesting.html", {"active_tab": "option_backtesting"})


@ensure_csrf_cookie
def nifty_paper_trading_page(request):
    return render(request, "nifty_suite/paper_trading.html", {"active_tab": "paper_trading"})


@ensure_csrf_cookie
def nifty_rl_agent_page(request):
    return render(request, "nifty_suite/rl_agent.html", {"active_tab": "rl_agent"})


@ensure_csrf_cookie
def nifty_rl_prediction_page(request):
    return render(request, "nifty_suite/rl_prediction.html", {"active_tab": "rl_prediction"})


# ---------------------------------------------------------------------------
# JSON APIs (Strictly Querying `DATABASES['nifty']`)
# ---------------------------------------------------------------------------
@require_GET
def api_nifty_overview(request):
    insts = _get_active_instruments()
    spot_q = _latest_quote(insts["SPOT"])
    vix_q = _latest_quote(insts["VIX"])
    fut_cur_q = _latest_quote(insts["FUT_CURRENT"])
    fut_nxt_q = _latest_quote(insts["FUT_NEXT"])

    basis = None
    basis_pct = None
    if spot_q.get("available") and fut_cur_q.get("available"):
        basis = round(fut_cur_q["ltp"] - spot_q["ltp"], 2)
        basis_pct = round(basis / spot_q["ltp"] * 100.0, 3) if spot_q["ltp"] else None

    vix_regime = classify_vix_regime(vix_q.get("ltp") if vix_q.get("available") else None)

    # Latest option chain summaries (one per expiry from most recent capture)
    opt_summaries = []
    latest_cap = (
        NiftyOptionChainSummary.objects.using("nifty")
        .aggregate(mx=Max("captured_at"))
        .get("mx")
    )
    if latest_cap:
        sums = (
            NiftyOptionChainSummary.objects.using("nifty")
            .filter(captured_at=latest_cap)
            .order_by("expiry_date")
        )
        for s in sums:
            opt_summaries.append(
                {
                    "expiry_date": str(s.expiry_date),
                    "expiry_type": s.expiry_type,
                    "captured_at_ist": _fmt_ist(s.captured_at),
                    "atm_strike": float(s.atm_strike) if s.atm_strike is not None else None,
                    "atm_straddle_price": float(s.atm_straddle_price) if s.atm_straddle_price is not None else None,
                    "ce_total_oi": s.ce_total_oi,
                    "pe_total_oi": s.pe_total_oi,
                    "ce_oi_change": s.ce_oi_change,
                    "pe_oi_change": s.pe_oi_change,
                    "pcr_oi": float(s.pcr_oi) if s.pcr_oi is not None else None,
                    "pcr_volume": float(s.pcr_volume) if s.pcr_volume is not None else None,
                    "max_pain_strike": float(s.max_pain_strike) if s.max_pain_strike is not None else None,
                    "ce_max_oi_strike": float(s.ce_max_oi_strike) if s.ce_max_oi_strike is not None else None,
                    "pe_max_oi_strike": float(s.pe_max_oi_strike) if s.pe_max_oi_strike is not None else None,
                    "avg_atm_iv": float(s.avg_atm_iv) if s.avg_atm_iv is not None else None,
                    "contract_count": s.contract_count,
                }
            )

    # 15m technical snapshot on Current Futures (fallback Spot)
    tech_inst = insts["FUT_CURRENT"] or insts["SPOT"]
    tech_latest = {}
    if tech_inst:
        bars = _fetch_series(tech_inst, "15m", 160)
        if bars:
            tech_latest = compute_indicator_pack(bars)["latest"]

    last_run = NiftyRefreshRun.objects.using("nifty").first()

    return JsonResponse(
        {
            "status": "ok",
            "database": "nifty",
            "spot": spot_q,
            "india_vix": {**vix_q, "regime": vix_regime},
            "fut_current": fut_cur_q,
            "fut_next": fut_nxt_q,
            "basis": basis,
            "basis_pct": basis_pct,
            "option_summaries": opt_summaries,
            "technical_15m": tech_latest,
            "last_refresh": {
                "status": last_run.status,
                "trigger": last_run.trigger,
                "finished_at_ist": _fmt_ist(last_run.finished_at or last_run.started_at),
                "message": last_run.message,
            }
            if last_run
            else None,
        }
    )


@require_GET
def api_nifty_candles(request):
    role = str(request.GET.get("role", "FUT_CURRENT")).upper()
    tf = str(request.GET.get("tf", "5m")).lower()
    if tf not in ("1m", "5m", "15m", "1h", "1d"):
        tf = "5m"
    try:
        limit = int(request.GET.get("limit", 250))
    except ValueError:
        limit = 250

    insts = _get_active_instruments()
    inst = insts.get(role) or insts.get("FUT_CURRENT") or insts.get("SPOT")
    if inst is None:
        return JsonResponse({"status": "error", "message": "No NIFTY instruments found in `nifty` DB."}, status=404)

    candles = _fetch_series(inst, tf, limit)
    vix_inst = insts.get("VIX")
    vix_series = _fetch_series(vix_inst, tf, limit) if vix_inst else []

    # Align India VIX by IST timestamp so charts can overlay VIX cleanly
    vix_by_time = {c["time_ist"]: c["close"] for c in vix_series}
    last_vix = vix_series[0]["close"] if vix_series else None
    for c in candles:
        if c["time_ist"] in vix_by_time:
            last_vix = vix_by_time[c["time_ist"]]
        c["vix"] = last_vix

    return JsonResponse(
        {
            "status": "ok",
            "role": inst.role,
            "symbol": inst.fyers_symbol,
            "expiry_date": str(inst.expiry_date) if inst.expiry_date else None,
            "lot_size": inst.lot_size,
            "timeframe": tf,
            "count": len(candles),
            "quote": _latest_quote(inst),
            "vix_quote": _latest_quote(vix_inst),
            "candles": candles,
            "instruments": [
                {
                    "role": k,
                    "symbol": v.fyers_symbol,
                    "expiry_date": str(v.expiry_date) if v.expiry_date else None,
                }
                for k, v in insts.items()
                if v is not None
            ],
        }
    )


@require_GET
def api_nifty_options(request):
    req_expiry = str(request.GET.get("expiry") or "").strip()

    latest_cap = (
        NiftyOptionChainSummary.objects.using("nifty")
        .aggregate(mx=Max("captured_at"))
        .get("mx")
    )
    if not latest_cap:
        return JsonResponse({"status": "ok", "available": False, "expiries": [], "rows": []})

    summaries = list(
        NiftyOptionChainSummary.objects.using("nifty")
        .filter(captured_at=latest_cap)
        .order_by("expiry_date")
    )
    expiries = [
        {
            "expiry_date": str(s.expiry_date),
            "expiry_type": s.expiry_type,
            "pcr_oi": float(s.pcr_oi) if s.pcr_oi is not None else None,
            "atm_straddle_price": float(s.atm_straddle_price) if s.atm_straddle_price is not None else None,
            "max_pain_strike": float(s.max_pain_strike) if s.max_pain_strike is not None else None,
        }
        for s in summaries
    ]

    selected_sum = summaries[0]
    if req_expiry:
        for s in summaries:
            if str(s.expiry_date) == req_expiry:
                selected_sum = s
                break

    snaps = list(
        NiftyOptionSnapshot.objects.using("nifty")
        .filter(captured_at=latest_cap, expiry_date=selected_sum.expiry_date)
        .order_by("strike_price", "option_type")
    )

    by_strike: dict[float, dict[str, Any]] = {}
    for sn in snaps:
        k = float(sn.strike_price)
        row = by_strike.setdefault(
            k,
            {
                "strike": k,
                "is_atm": selected_sum.atm_strike is not None and abs(k - float(selected_sum.atm_strike)) < 0.01,
                "ce": None,
                "pe": None,
            },
        )
        side_data = {
            "symbol": sn.fyers_symbol,
            "ltp": float(sn.ltp),
            "change": float(sn.ltp_change),
            "change_pct": float(sn.ltp_change_pct),
            "bid": float(sn.bid),
            "ask": float(sn.ask),
            "oi": sn.oi,
            "oi_change": sn.oi_change,
            "volume": sn.volume,
            "iv": float(sn.iv) if sn.iv is not None else None,
            "delta": float(sn.delta) if sn.delta is not None else None,
            "gamma": float(sn.gamma) if sn.gamma is not None else None,
            "theta": float(sn.theta) if sn.theta is not None else None,
            "vega": float(sn.vega) if sn.vega is not None else None,
        }
        if sn.option_type == "CE":
            row["ce"] = side_data
        else:
            row["pe"] = side_data

    rows = [by_strike[k] for k in sorted(by_strike.keys())]
    vix_val = float(selected_sum.india_vix) if selected_sum.india_vix is not None else None

    return JsonResponse(
        {
            "status": "ok",
            "available": True,
            "captured_at_ist": _fmt_ist(selected_sum.captured_at),
            "selected_expiry": str(selected_sum.expiry_date),
            "expiry_type": selected_sum.expiry_type,
            "expiries": expiries,
            "summary": {
                "spot_price": float(selected_sum.spot_price),
                "futures_price": float(selected_sum.futures_price) if selected_sum.futures_price is not None else None,
                "india_vix": vix_val,
                "vix_regime": classify_vix_regime(vix_val),
                "atm_strike": float(selected_sum.atm_strike) if selected_sum.atm_strike is not None else None,
                "atm_straddle_price": float(selected_sum.atm_straddle_price) if selected_sum.atm_straddle_price is not None else None,
                "ce_total_oi": selected_sum.ce_total_oi,
                "pe_total_oi": selected_sum.pe_total_oi,
                "ce_oi_change": selected_sum.ce_oi_change,
                "pe_oi_change": selected_sum.pe_oi_change,
                "pcr_oi": float(selected_sum.pcr_oi) if selected_sum.pcr_oi is not None else None,
                "pcr_volume": float(selected_sum.pcr_volume) if selected_sum.pcr_volume is not None else None,
                "max_pain_strike": float(selected_sum.max_pain_strike) if selected_sum.max_pain_strike is not None else None,
                "ce_max_oi_strike": float(selected_sum.ce_max_oi_strike) if selected_sum.ce_max_oi_strike is not None else None,
                "pe_max_oi_strike": float(selected_sum.pe_max_oi_strike) if selected_sum.pe_max_oi_strike is not None else None,
                "avg_atm_iv": float(selected_sum.avg_atm_iv) if selected_sum.avg_atm_iv is not None else None,
            },
            "rows": rows,
        }
    )


@require_GET
def api_nifty_indicators(request):
    role = str(request.GET.get("role", "FUT_CURRENT")).upper()
    tf = str(request.GET.get("tf", "15m")).lower()
    if tf not in ("5m", "15m", "1h", "1d"):
        tf = "15m"
    try:
        limit = int(request.GET.get("limit", 220))
    except ValueError:
        limit = 220

    insts = _get_active_instruments()
    inst = insts.get(role) or insts.get("FUT_CURRENT") or insts.get("SPOT")
    if inst is None:
        return JsonResponse({"status": "error", "message": "No NIFTY instruments available."}, status=404)

    bars = _fetch_series(inst, tf, max(limit, 80))
    pack = compute_indicator_pack(bars)
    vix_q = _latest_quote(insts.get("VIX"))
    vix_val = vix_q.get("ltp") if vix_q.get("available") else None

    return JsonResponse(
        {
            "status": "ok",
            "role": inst.role,
            "symbol": inst.fyers_symbol,
            "timeframe": tf,
            "latest": pack["latest"],
            "series": pack["series"][-limit:],
            "india_vix": {**vix_q, "regime": classify_vix_regime(vix_val)},
        }
    )


@require_GET
def api_nifty_data_centre(request):
    db_size = "N/A"
    try:
        with connections["nifty"].cursor() as cur:
            cur.execute("SELECT pg_size_pretty(pg_database_size(current_database()))")
            row = cur.fetchone()
            if row:
                db_size = row[0]
    except Exception:
        pass

    instruments_info = []
    for inst in NiftyInstrument.objects.using("nifty").all().order_by("role", "expiry_date"):
        agg1m = NiftyCandle1m.objects.using("nifty").filter(instrument=inst).aggregate(
            cnt=Count("id"), mn=Min("timestamp"), mx=Max("timestamp")
        )
        agg_multi = NiftyAggregateCandle.objects.using("nifty").filter(instrument=inst).count()
        instruments_info.append(
            {
                "role": inst.role,
                "symbol": inst.fyers_symbol,
                "expiry_date": str(inst.expiry_date) if inst.expiry_date else "—",
                "lot_size": inst.lot_size,
                "is_active": inst.is_active,
                "candles_1m": agg1m["cnt"] or 0,
                "aggregates": agg_multi,
                "first_ist": _fmt_ist(agg1m["mn"]),
                "latest_ist": _fmt_ist(agg1m["mx"]),
            }
        )

    opt_rows = NiftyOptionSnapshot.objects.using("nifty").count()
    opt_summaries = NiftyOptionChainSummary.objects.using("nifty").count()
    opt_latest = NiftyOptionChainSummary.objects.using("nifty").aggregate(mx=Max("captured_at")).get("mx")

    runs = [
        {
            "id": r.id,
            "started_at_ist": _fmt_ist(r.started_at),
            "finished_at_ist": _fmt_ist(r.finished_at),
            "status": r.status,
            "trigger": r.trigger,
            "candles_1m_saved": r.candles_1m_saved,
            "aggregates_saved": r.aggregates_saved,
            "options_saved": r.options_saved,
            "current_fut": r.current_fut_symbol,
            "next_fut": r.next_fut_symbol,
            "message": r.message,
        }
        for r in NiftyRefreshRun.objects.using("nifty").all()[:15]
    ]

    return JsonResponse(
        {
            "status": "ok",
            "database_name": "nifty",
            "database_size": db_size,
            "total_1m_candles": NiftyCandle1m.objects.using("nifty").count(),
            "total_aggregates": NiftyAggregateCandle.objects.using("nifty").count(),
            "total_option_rows": opt_rows,
            "total_option_captures": opt_summaries,
            "latest_option_ist": _fmt_ist(opt_latest),
            "instruments": instruments_info,
            "recent_runs": runs,
        }
    )


@require_POST
def api_nifty_refresh(request):
    try:
        days = int(request.GET.get("days", 5))
    except ValueError:
        days = 5
    days = max(1, min(days, 60))
    res = run_nifty_refresh(days=days, trigger="MANUAL", force_master=False, include_options=True)
    status_code = 200 if res.get("status") == "ok" else 500
    return JsonResponse(res, status=status_code)


@require_GET
def api_nifty_export_csv(request):
    role = str(request.GET.get("role", "FUT_CURRENT")).upper()
    tf = str(request.GET.get("tf", "15m")).lower()
    if tf not in ("1m", "5m", "15m", "1h", "1d"):
        tf = "15m"
    try:
        limit = int(request.GET.get("limit", 1000))
    except ValueError:
        limit = 1000

    insts = _get_active_instruments()
    inst = insts.get(role) or insts.get("FUT_CURRENT") or insts.get("SPOT")
    if inst is None:
        return HttpResponse("No NIFTY instrument found.", status=404)

    rows = _fetch_series(inst, tf, limit)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["symbol", "timeframe", "time_ist", "open", "high", "low", "close", "volume", "open_interest"])
    for r in rows:
        writer.writerow(
            [inst.fyers_symbol, tf, r["time_ist"], r["open"], r["high"], r["low"], r["close"], r["volume"], r["oi"]]
        )
    resp = HttpResponse(buf.getvalue(), content_type="text/csv")
    safe_name = inst.fyers_symbol.replace(":", "_")
    resp["Content-Disposition"] = f'attachment; filename="{safe_name}_{tf}.csv"'
    return resp


# ---------------------------------------------------------------------------
# Phase 2 JSON APIs — Strategy, Payoff, Paper Portfolio & Backtesters (`nifty` DB)
# ---------------------------------------------------------------------------
def _read_json_body(request) -> dict[str, Any]:
    try:
        return json.loads(request.body.decode("utf-8") or "{}")
    except Exception:
        return {}


@require_GET
def api_nifty_strategy_analytics(request):
    expiry = str(request.GET.get("expiry") or "").strip()
    return JsonResponse(get_strategy_analytics(req_expiry=expiry))


@require_POST
def api_nifty_strategy_payoff(request):
    body = _read_json_body(request)
    res = compute_payoff_analysis(
        legs=body.get("legs") or [],
        spot=float(body.get("spot") or 0),
        expiry_date_str=str(body.get("expiry_date") or ""),
        lot_size=int(body.get("lot_size") or 65),
        iv_shift_pct=float(body.get("iv_shift_pct") or 0.0),
    )
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_GET
def api_nifty_paper_portfolio(request):
    return JsonResponse(get_nifty_paper_portfolio())


@require_POST
def api_nifty_paper_open(request):
    body = _read_json_body(request)
    res = open_nifty_paper_positions(body)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_POST
def api_nifty_paper_close(request):
    body = _read_json_body(request)
    try:
        pid = int(body.get("id"))
    except Exception:
        return JsonResponse({"status": "error", "message": "Invalid position id."}, status=400)
    exit_px = body.get("exit_price")
    res = close_nifty_paper_position(pid, float(exit_px) if exit_px not in (None, "") else None)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_POST
def api_nifty_paper_delete(request):
    body = _read_json_body(request)
    try:
        pid = int(body.get("id"))
    except Exception:
        return JsonResponse({"status": "error", "message": "Invalid position id."}, status=400)
    deleted, _ = NiftyPaperPosition.objects.using("nifty").filter(id=pid).delete()
    return JsonResponse({"status": "ok", "deleted": deleted})


@require_GET
def api_nifty_paper_export_csv(request):
    rows = list(NiftyPaperPosition.objects.using("nifty").all()[:500])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created_ist", "strategy", "symbol", "side", "lots", "lot_size", "entry", "exit", "status", "realized_pnl", "notes"])
    for r in rows:
        w.writerow([
            r.id, _fmt_ist(r.created_at), r.strategy_name, r.instrument_symbol,
            r.side, r.lots, r.lot_size, r.entry_price, r.exit_price or "",
            r.status, r.realized_pnl, r.notes,
        ])
    resp = HttpResponse(buf.getvalue(), content_type="text/csv")
    resp["Content-Disposition"] = 'attachment; filename="nifty_paper_portfolio.csv"'
    return resp


@require_POST
def api_nifty_backtest_technical_run(request):
    body = _read_json_body(request)
    save_run = bool(body.get("save_run", True))
    res = run_nifty_technical_backtest(body, save_run=save_run)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_POST
def api_nifty_backtest_technical_optimize(request):
    body = _read_json_body(request)
    res = optimize_nifty_technical_strategy(body)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_POST
def api_nifty_backtest_option_run(request):
    body = _read_json_body(request)
    save_run = bool(body.get("save_run", True))
    res = run_nifty_option_backtest(body, save_run=save_run)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_POST
def api_nifty_backtest_option_optimize(request):
    body = _read_json_body(request)
    res = optimize_nifty_option_strategy(body)
    return JsonResponse(res, status=200 if res.get("status") == "ok" else 400)


@require_GET
def api_nifty_backtest_history(request):
    engine = str(request.GET.get("engine") or "").upper()
    qs = NiftyBacktestRun.objects.using("nifty").all()
    if engine in ("TECHNICAL", "OPTION"):
        qs = qs.filter(engine=engine)
    runs = [
        {
            "id": r.id,
            "created_at_ist": _fmt_ist(r.created_at),
            "engine": r.engine,
            "strategy_name": r.strategy_name,
            "timeframe": r.timeframe,
            "params": r.params_json,
            "metrics": r.metrics_json,
        }
        for r in qs[:25]
    ]
    return JsonResponse({"status": "ok", "runs": runs})


@require_GET
def api_nifty_backtest_export_csv(request, run_id: int):
    run = NiftyBacktestRun.objects.using("nifty").filter(id=run_id).first()
    if not run:
        return HttpResponse("Backtest run not found.", status=404)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["side", "entry_time", "exit_time", "entry_price", "exit_price", "vix_at_entry", "qty", "gross_pnl", "net_pnl", "reason"])
    for t in run.trades_json or []:
        w.writerow([
            t.get("side"), t.get("entry_time"), t.get("exit_time"),
            t.get("entry_price"), t.get("exit_price"), t.get("vix_at_entry"),
            t.get("qty"), t.get("gross_pnl"), t.get("net_pnl"), t.get("reason"),
        ])
    resp = HttpResponse(buf.getvalue(), content_type="text/csv")
    resp["Content-Disposition"] = f'attachment; filename="nifty_backtest_run_{run_id}.csv"'
    return resp


# ---------------------------------------------------------------------------
# Phase 3 JSON APIs — VIX-Aware RL Agent, PPO Trainer & Adaptive Paper Board
# ---------------------------------------------------------------------------
@require_GET
def api_nifty_rl_agent(request):
    tf = str(request.GET.get("tf") or "15m").lower()
    return JsonResponse(compute_nifty_rl_agent_dashboard(tf=tf))


@require_GET
def api_nifty_rl_prediction_status(request):
    tf = str(request.GET.get("tf") or "1h").lower()
    status_data = get_nifty_training_status()
    pred = predict_nifty_ppo(tf=tf)
    agent = compute_nifty_rl_agent_dashboard(tf=tf)
    return JsonResponse(
        {
            "status": "ok",
            "training": status_data["training"],
            "runs": status_data["runs"],
            "prediction": pred,
            "features": agent if agent.get("status") == "ok" else {},
        }
    )


@require_POST
def api_nifty_rl_prediction_train(request):
    body = _read_json_body(request)
    tf = str(body.get("timeframe") or "1h").lower()
    mode = str(body.get("mode") or "long_short").lower()
    try:
        timesteps = int(body.get("timesteps") or 12000)
    except ValueError:
        timesteps = 12000
    res = start_nifty_ppo_training_async(timeframe=tf, mode=mode, timesteps=timesteps)
    return JsonResponse(res, status=200 if res.get("status") in ("started", "busy") else 400)


@require_GET
def api_nifty_paper_trading_board(request):
    tf = str(request.GET.get("tf") or "1h").lower()
    return JsonResponse(build_nifty_paper_board(tf=tf))
