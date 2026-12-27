"""Read-only Django views & JSON APIs for the Advanced Option Strategy workspace."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

from .advanced_paper_portfolio import (
    activate_bot_playbook_strategy,
    add_capital_cashflow,
    add_paper_position,
    close_paper_position,
    delete_bot_playbook_strategy,
    delete_capital_cashflow,
    delete_paper_position,
    evaluate_auto_sd1_paper_bot,
    export_capital_ledger_csv,
    export_pnl_snapshots_csv,
    export_positions_csv,
    get_auto_sd1_bot_config,
    get_capital_xirr_summary,
    list_bot_playbook_strategies,
    refresh_and_evaluate_portfolio,
    save_bot_playbook_strategy,
    update_auto_sd1_bot_config,
    update_portfolio_settings,
    update_position_sl_target,
)
from .advanced_strategy_engine import (
    evaluate_strategy_payoff,
    get_expiry_trades_payload,
    get_intraday_iv_charts_payload,
    get_lot_sizes,
    get_multistrike_oi_payload,
    get_nse_fii_dii_payload,
    get_oi_charts_payload,
    get_option_chain_payload,
    get_stocks_overview_payload,
    get_straddle_strangle_payload,
    get_technical_signals_payload,
    run_options_screener,
    run_strategy_wizard,
)
from .straddle_decay_tracker import (
    export_straddle_decay_csv,
    get_straddle_monthly_report,
    sync_straddle_daily_decay,
)
from .telegram_notifier import (
    get_telegram_config,
    send_test_telegram_alert,
    update_telegram_config,
)

logger = logging.getLogger(__name__)


def _opt_float(val):
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val, default=0):
    if val is None or str(val).strip() == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


@never_cache
def advanced_strategy_dashboard(request: HttpRequest) -> HttpResponse:
    """Render the dedicated Advanced Option Strategy page (paper/manual only)."""
    static_dir = Path(__file__).resolve().parent / "static" / "chain"
    js_path = static_dir / "advanced_strategy.js"
    css_path = static_dir / "advanced_strategy.css"
    ver = int(max(
        js_path.stat().st_mtime if js_path.exists() else 0,
        css_path.stat().st_mtime if css_path.exists() else 0,
    ))
    return render(
        request,
        "chain/advanced_strategy.html",
        {
            "supported_symbols": sorted(SUPPORTED_SYMBOLS),
            "lot_sizes_json": json.dumps(get_lot_sizes()),
            "asset_version": str(ver),
        },
    )


@require_GET
@never_cache
def adv_option_chain_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    try:
        return JsonResponse(get_option_chain_payload(symbol, expiry_str=expiry))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Advanced option chain API failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Failed to load option chain."}, status=500)


@require_POST
@never_cache
def adv_payoff_api(request: HttpRequest) -> JsonResponse:
    """Evaluate custom multi-leg payoff, Greeks, POP, Breakevens, and What-If sliders."""
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)

    legs = body.get("legs") or []
    spot = _opt_float(body.get("spot"))
    lot_size = _opt_int(body.get("lot_size"), 1)
    dte_days = _opt_float(body.get("dte_days"))
    atm_iv = _opt_float(body.get("atm_iv")) or 16.0
    spot_shift = _opt_float(body.get("spot_shift_pct")) or 0.0
    dte_override = _opt_float(body.get("dte_override"))
    iv_shift = _opt_float(body.get("iv_shift_pct")) or 0.0
    target_price = _opt_float(body.get("target_price"))

    if not spot or spot <= 0:
        return JsonResponse({"status": "error", "error": "Positive spot price is required."}, status=400)

    try:
        result = evaluate_strategy_payoff(
            legs,
            spot=spot,
            lot_size=lot_size,
            dte_days=dte_days if dte_days is not None else 7.0,
            atm_iv=atm_iv,
            spot_shift_pct=spot_shift,
            dte_override=dte_override,
            iv_shift_pct=iv_shift,
            target_price=target_price,
        )
        return JsonResponse({"status": "ok", **result})
    except Exception:
        logger.exception("Payoff evaluation failed")
        return JsonResponse({"status": "error", "error": "Payoff calculation failed."}, status=500)


@require_GET
@never_cache
def adv_wizard_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    view = (request.GET.get("view") or "neutral").strip().lower()
    target = _opt_float(request.GET.get("target_price"))
    try:
        return JsonResponse(run_strategy_wizard(symbol, expiry=expiry, view=view, target_price=target))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Strategy wizard failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Strategy wizard failed."}, status=500)


@require_GET
@never_cache
def adv_expiry_trades_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    try:
        return JsonResponse(get_expiry_trades_payload(symbol, expiry=expiry))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Expiry trades failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Expiry trades failed."}, status=500)


@require_GET
@never_cache
def adv_oi_charts_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    days = _opt_int(request.GET.get("days"), 3)
    try:
        return JsonResponse(get_oi_charts_payload(symbol, expiry=expiry, days=days))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("OI charts failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "OI charts failed."}, status=500)


@require_GET
@never_cache
def adv_multistrike_oi_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    days = _opt_int(request.GET.get("days"), 3)
    raw_legs = (request.GET.get("legs") or "").strip()
    legs_spec = None
    if raw_legs:
        parsed = []
        for token in raw_legs.split(","):
            parts = token.strip().split(":")
            if len(parts) == 2:
                k = _opt_float(parts[0])
                t = parts[1].strip().upper()
                if k is not None and t in ("CE", "PE"):
                    parsed.append((k, t))
        if parsed:
            legs_spec = parsed
    try:
        return JsonResponse(get_multistrike_oi_payload(symbol, expiry=expiry, legs_spec=legs_spec, days=days))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Multistrike OI failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Multistrike OI failed."}, status=500)


@require_GET
@never_cache
def adv_straddle_strangle_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    days = _opt_int(request.GET.get("days"), 3)
    raw_pairs = (request.GET.get("pairs") or "").strip()
    pairs = None
    if raw_pairs:
        parsed = []
        for tok in raw_pairs.split(","):
            parts = tok.strip().split(":")
            if len(parts) == 2:
                ck = _opt_float(parts[0])
                pk = _opt_float(parts[1])
                if ck is not None and pk is not None:
                    lbl = f"Straddle ({int(ck)})" if abs(ck - pk) < 1e-6 else f"Strangle ({int(ck)}CE/{int(pk)}PE)"
                    parsed.append((ck, pk, lbl))
        if parsed:
            pairs = parsed
    try:
        return JsonResponse(get_straddle_strangle_payload(symbol, expiry=expiry, days=days, pairs=pairs))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Straddle-Strangle failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Straddle-Strangle chart failed."}, status=500)


@require_GET
@never_cache
def adv_iv_charts_api(request: HttpRequest) -> JsonResponse:
    """Return Intraday IV Charts (ATM IV + 0.60–0.70Δ Strike IV + Smile/Skew) & Live Rising-IV Buyer Alert."""
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    expiry = (request.GET.get("expiry") or "").strip() or None
    days = _opt_int(request.GET.get("days"), 3)
    custom_strike = _opt_float(request.GET.get("custom_strike"))
    min_iv_rise = _opt_float(request.GET.get("min_iv_rise")) or 0.40
    max_iv_cap = _opt_float(request.GET.get("max_iv_cap")) or 24.0
    delta_min = _opt_float(request.GET.get("delta_min")) or 0.60
    delta_max = _opt_float(request.GET.get("delta_max")) or 0.70
    try:
        return JsonResponse(
            get_intraday_iv_charts_payload(
                symbol,
                expiry=expiry,
                days=days,
                custom_strike=custom_strike,
                min_iv_rise=min_iv_rise,
                max_iv_cap=max_iv_cap,
                delta_min=delta_min,
                delta_max=delta_max,
            )
        )
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Intraday IV charts failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Intraday IV charts failed."}, status=500)


@require_GET
@never_cache
def adv_stocks_overview_api(request: HttpRequest) -> JsonResponse:
    try:
        return JsonResponse(get_stocks_overview_payload())
    except Exception:
        logger.exception("Stocks overview API failed")
        return JsonResponse({"status": "error", "error": "Stocks overview failed."}, status=500)


@require_GET
@never_cache
def adv_screener_api(request: HttpRequest) -> JsonResponse:
    try:
        payload = run_options_screener(
            symbol=request.GET.get("symbol", "ALL"),
            option_type=request.GET.get("option_type", "ALL"),
            moneyness=request.GET.get("moneyness", "ALL"),
            min_iv=_opt_float(request.GET.get("min_iv")),
            max_iv=_opt_float(request.GET.get("max_iv")),
            min_abs_delta=_opt_float(request.GET.get("min_abs_delta")),
            max_abs_delta=_opt_float(request.GET.get("max_abs_delta")),
            min_oi=_opt_int(request.GET.get("min_oi"), 0),
            min_volume=_opt_int(request.GET.get("min_volume"), 0),
            buildup=request.GET.get("buildup", "ALL"),
            sort_by=request.GET.get("sort_by", "oi"),
            limit=_opt_int(request.GET.get("limit"), 80),
        )
        return JsonResponse(payload)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Options screener failed")
        return JsonResponse({"status": "error", "error": "Options screener failed."}, status=500)


@require_GET
@never_cache
def adv_technical_signals_api(request: HttpRequest) -> JsonResponse:
    timeframe = (request.GET.get("timeframe") or "1h").strip()
    try:
        return JsonResponse(get_technical_signals_payload(timeframe=timeframe))
    except Exception:
        logger.exception("Technical signals failed")
        return JsonResponse({"status": "error", "error": "Technical signals failed."}, status=500)


@require_GET
@never_cache
def adv_nse_fii_dii_api(request: HttpRequest) -> JsonResponse:
    force = (request.GET.get("force") or "").strip().lower() in ("1", "true", "yes")
    try:
        return JsonResponse(get_nse_fii_dii_payload(force_refresh=force))
    except Exception:
        logger.exception("NSE FII/DII & Delivery fetch failed")
        return JsonResponse({"status": "error", "error": "Failed to fetch NSE FII/DII data."}, status=500)


@require_GET
@never_cache
def adv_paper_portfolio_api(request: HttpRequest) -> JsonResponse:
    segment = (request.GET.get("segment") or "ALL").strip().upper()
    force_snap = (request.GET.get("snapshot") or "").strip().lower() in ("1", "true", "yes")
    try:
        return JsonResponse(
            refresh_and_evaluate_portfolio(
                segment_filter=segment,
                record_snapshot=True,
                force_snapshot=force_snap,
            )
        )
    except Exception:
        logger.exception("Paper portfolio refresh failed")
        return JsonResponse({"status": "error", "error": "Paper portfolio refresh failed."}, status=500)


@require_POST
@never_cache
def adv_paper_open_api(request: HttpRequest) -> JsonResponse:
    """Open one or multiple simulated paper positions (EQUITY, FUTURE, OPTION) in SQLite."""
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)

    items = body.get("positions") if isinstance(body.get("positions"), list) else [body]
    created = []
    try:
        for item in items:
            pos = add_paper_position(
                segment=item.get("segment", "OPTION"),
                underlying=item.get("underlying", "BANKNIFTY"),
                side=item.get("side", "BUY"),
                lots=_opt_int(item.get("lots"), 1),
                contract_symbol=item.get("contract_symbol", ""),
                product=item.get("product") or None,
                strike=_opt_float(item.get("strike")),
                option_type=item.get("option_type", ""),
                expiry_date=item.get("expiry_date", ""),
                entry_price=_opt_float(item.get("entry_price")),
                sl_price=_opt_float(item.get("sl_price")),
                sl_pct=_opt_float(item.get("sl_pct")),
                target_price=_opt_float(item.get("target_price")),
                target_pct=_opt_float(item.get("target_pct")),
                notes=item.get("notes", ""),
            )
            created.append(pos)
        portfolio = refresh_and_evaluate_portfolio(record_snapshot=True, force_snapshot=True)
        return JsonResponse({"status": "ok", "created_count": len(created), "created": created, "portfolio": portfolio})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Failed to open paper position(s)")
        return JsonResponse({"status": "error", "error": "Could not open paper position."}, status=500)


@require_POST
@never_cache
def adv_paper_close_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    pos_id = _opt_int(body.get("id"), 0)
    if pos_id <= 0:
        return JsonResponse({"status": "error", "error": "Valid position id is required."}, status=400)
    try:
        closed = close_paper_position(
            pos_id,
            close_price=_opt_float(body.get("close_price")),
            close_reason=body.get("reason") or "Closed manually",
        )
        portfolio = refresh_and_evaluate_portfolio(record_snapshot=True, force_snapshot=True)
        return JsonResponse({"status": "ok", "closed": closed, "portfolio": portfolio})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)


@require_POST
@never_cache
def adv_paper_sl_target_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    pos_id = _opt_int(body.get("id"), 0)
    if pos_id <= 0:
        return JsonResponse({"status": "error", "error": "Valid position id is required."}, status=400)
    try:
        updated = update_position_sl_target(
            pos_id,
            sl_price=_opt_float(body.get("sl_price")),
            sl_pct=_opt_float(body.get("sl_pct")),
            target_price=_opt_float(body.get("target_price")),
            target_pct=_opt_float(body.get("target_pct")),
        )
        portfolio = refresh_and_evaluate_portfolio(record_snapshot=False)
        return JsonResponse({"status": "ok", "position": updated, "portfolio": portfolio})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)


@require_POST
@never_cache
def adv_paper_settings_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    try:
        settings = update_portfolio_settings(
            sl_target_mode=body.get("sl_target_mode"),
            combined_sl_inr=_opt_float(body.get("combined_sl_inr")),
            combined_sl_pct=_opt_float(body.get("combined_sl_pct")),
            combined_target_inr=_opt_float(body.get("combined_target_inr")),
            combined_target_pct=_opt_float(body.get("combined_target_pct")),
            combined_scope=body.get("combined_scope"),
            clear_combined=bool(body.get("clear_combined")),
        )
        portfolio = refresh_and_evaluate_portfolio(record_snapshot=False)
        return JsonResponse({"status": "ok", "settings": settings, "portfolio": portfolio})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)


@require_GET
@never_cache
def adv_paper_auto_sd1_api(request: HttpRequest) -> JsonResponse:
    """Evaluate & return the Automated ±1σ SD Breakout + 0.65Δ + KAMA Paper Bot status & events."""
    try:
        return JsonResponse(evaluate_auto_sd1_paper_bot(allow_actions=True))
    except Exception:
        logger.exception("Auto ±1σ paper bot evaluation failed")
        return JsonResponse({"status": "error", "error": "Auto paper bot evaluation failed."}, status=500)


@require_POST
@never_cache
def adv_paper_auto_sd1_config_api(request: HttpRequest) -> JsonResponse:
    """Enable/disable or tune the Automated ±1σ SD Breakout + KAMA Paper Bot settings."""
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    try:
        cfg = update_auto_sd1_bot_config(
            enabled=body.get("enabled") if "enabled" in body else None,
            symbol=body.get("symbol"),
            lots=_opt_int(body.get("lots")) if "lots" in body else None,
            target_delta=_opt_float(body.get("target_delta")),
            sl_pct=_opt_float(body.get("sl_pct")),
            target_pct=_opt_float(body.get("target_pct")),
            max_iv_pct=_opt_float(body.get("max_iv_pct")),
            use_kama_exit=body.get("use_kama_exit") if "use_kama_exit" in body else None,
            entry_start=body.get("entry_start"),
            entry_cutoff=body.get("entry_cutoff"),
            exit_time=body.get("exit_time"),
            strategy_code=body.get("strategy_code"),
            strategy_name=body.get("strategy_name"),
            entry_filter=body.get("entry_filter"),
            min_adx=_opt_float(body.get("min_adx")),
            min_iv_rise=_opt_float(body.get("min_iv_rise")),
            max_trade_capital_inr=_opt_float(body.get("max_trade_capital_inr")),
            reset_today_lock=bool(body.get("reset_today_lock", False)),
        )
        ev = evaluate_auto_sd1_paper_bot(allow_actions=True)
        ev["config"] = cfg
        return JsonResponse(ev)
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Auto ±1σ paper bot config update failed")
        return JsonResponse({"status": "error", "error": "Failed to update Auto Paper Bot settings."}, status=500)


@require_GET
@never_cache
def adv_paper_playbook_list_api(request: HttpRequest) -> JsonResponse:
    try:
        return JsonResponse({
            "status": "ok",
            "playbook": list_bot_playbook_strategies(),
            "active_config": get_auto_sd1_bot_config(),
        })
    except Exception:
        logger.exception("Playbook list failed")
        return JsonResponse({"status": "error", "error": "Could not load Strategy Playbook."}, status=500)


@require_POST
@never_cache
def adv_paper_playbook_save_api(request: HttpRequest) -> JsonResponse:
    """Save any verified low-DD / ≥20% CAGR scenario into the persistent Playbook (with plain-English description)."""
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    try:
        saved = save_bot_playbook_strategy(
            name=str(body.get("name") or "").strip(),
            description=str(body.get("description") or "").strip(),
            when_to_use=str(body.get("when_to_use") or "").strip(),
            backtest_summary=str(body.get("backtest_summary") or "").strip(),
            symbol=str(body.get("symbol") or "BANKNIFTY").upper().strip(),
            mode=str(body.get("mode") or "intraday").lower().strip(),
            option_strategy=str(body.get("option_strategy") or "auto_directional_buy").strip(),
            entry_filter=str(body.get("entry_filter") or "iv_rising_buy").strip(),
            entry_start=str(body.get("entry_start") or "11:00").strip(),
            entry_cutoff=str(body.get("entry_cutoff") or "14:45").strip(),
            exit_time=str(body.get("exit_time") or "15:25").strip(),
            target_delta=_opt_float(body.get("target_delta")) or 0.50,
            sl_pct=_opt_float(body.get("sl_pct")) if body.get("sl_pct") not in (None, "") else 25.0,
            target_pct=_opt_float(body.get("target_pct")) if body.get("target_pct") not in (None, "") else 40.0,
            max_iv_pct=_opt_float(body.get("max_iv_pct")) or 18.0,
            min_adx=_opt_float(body.get("min_adx")) or 20.0,
            min_iv_rise=_opt_float(body.get("min_iv_rise")) or 0.40,
            use_kama_exit=bool(body.get("use_kama_exit", False)),
            est_cagr_pct=_opt_float(body.get("est_cagr_pct")),
            max_dd_pct=_opt_float(body.get("max_dd_pct")),
            win_rate_pct=_opt_float(body.get("win_rate_pct")),
            profit_factor=_opt_float(body.get("profit_factor")),
            rank_slot=_opt_int(body.get("rank_slot"), 0),
            activate=bool(body.get("activate", False)),
        )
        return JsonResponse({
            "status": "ok",
            "saved": saved,
            "playbook": list_bot_playbook_strategies(),
        })
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Playbook save failed")
        return JsonResponse({"status": "error", "error": "Could not save strategy to Playbook."}, status=500)


@require_POST
@never_cache
def adv_paper_playbook_activate_api(request: HttpRequest) -> JsonResponse:
    """Activate a Playbook strategy in the Auto Paper Bot with 1 click."""
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    sid = body.get("strategy_id") or body.get("code")
    if not sid:
        return JsonResponse({"status": "error", "error": "strategy_id or code is required."}, status=400)
    try:
        activate_bot_playbook_strategy(sid)
        return JsonResponse(evaluate_auto_sd1_paper_bot(allow_actions=False))
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Playbook activate failed")
        return JsonResponse({"status": "error", "error": "Failed to activate Playbook strategy."}, status=500)


@require_POST
@never_cache
def adv_paper_playbook_delete_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    sid = _opt_int(body.get("id"), 0)
    if sid <= 0:
        return JsonResponse({"status": "error", "error": "Valid id required."}, status=400)
    try:
        delete_bot_playbook_strategy(sid)
        return JsonResponse({"status": "ok", "playbook": list_bot_playbook_strategies()})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)


@require_GET
@never_cache
def adv_paper_cashflows_api(request: HttpRequest) -> JsonResponse:
    try:
        return JsonResponse({"status": "ok", "capital_xirr": get_capital_xirr_summary()})
    except Exception:
        logger.exception("Capital cashflows fetch failed")
        return JsonResponse({"status": "error", "error": "Failed to load capital cashflows."}, status=500)


@require_POST
@never_cache
def adv_paper_cashflow_add_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    try:
        entry = add_capital_cashflow(
            tx_type=str(body.get("tx_type") or "DEPOSIT"),
            amount_inr=float(body.get("amount_inr") or 0),
            tx_date=(body.get("tx_date") or "").strip() or None,
            notes=str(body.get("notes") or "").strip(),
        )
        return JsonResponse({"status": "ok", "entry": entry, "capital_xirr": get_capital_xirr_summary()})
    except (ValueError, TypeError) as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Capital cashflow add failed")
        return JsonResponse({"status": "error", "error": "Failed to log capital cashflow."}, status=500)


@require_POST
@never_cache
def adv_paper_cashflow_delete_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    eid = _opt_int(body.get("id"), 0)
    if eid <= 0:
        return JsonResponse({"status": "error", "error": "Valid id required."}, status=400)
    delete_capital_cashflow(eid)
    return JsonResponse({"status": "ok", "capital_xirr": get_capital_xirr_summary()})


@require_GET
@never_cache
def adv_paper_cashflows_csv_api(request: HttpRequest) -> HttpResponse:
    csv_text = export_capital_ledger_csv()
    resp = HttpResponse(csv_text, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = 'attachment; filename="paper_capital_xirr_ledger.csv"'
    return resp


@require_GET
@never_cache
def adv_paper_telegram_api(request: HttpRequest) -> JsonResponse:
    return JsonResponse({"status": "ok", "telegram": get_telegram_config(mask_token=True)})


@require_POST
@never_cache
def adv_paper_telegram_save_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    cfg = update_telegram_config(
        enabled=body.get("enabled") if "enabled" in body else None,
        bot_token=body.get("bot_token"),
        chat_id=body.get("chat_id"),
    )
    return JsonResponse({"status": "ok", "telegram": cfg})


@require_POST
@never_cache
def adv_paper_telegram_test_api(request: HttpRequest) -> JsonResponse:
    res = send_test_telegram_alert()
    return JsonResponse({"status": "ok" if res["sent"] else "error", "result": res, "telegram": get_telegram_config(mask_token=True)})


@require_POST
@never_cache
def adv_paper_delete_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "Invalid JSON body."}, status=400)
    pos_id = _opt_int(body.get("id"), 0)
    if pos_id <= 0:
        return JsonResponse({"status": "error", "error": "Valid position id is required."}, status=400)
    deleted = delete_paper_position(pos_id)
    return JsonResponse({"status": "ok", "deleted": deleted})


@require_GET
@never_cache
def adv_paper_export_positions_csv_api(request: HttpRequest) -> HttpResponse:
    seg = (request.GET.get("segment") or "ALL").strip().upper()
    csv_text = export_positions_csv(segment=seg)
    resp = HttpResponse(csv_text, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="paper_positions_{seg.lower()}.csv"'
    return resp


@require_GET
@never_cache
def adv_paper_export_pnl_csv_api(request: HttpRequest) -> HttpResponse:
    csv_text = export_pnl_snapshots_csv()
    resp = HttpResponse(csv_text, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = 'attachment; filename="paper_live_pnl_history.csv"'
    return resp


@require_GET
@never_cache
def adv_straddle_monthly_api(request: HttpRequest) -> JsonResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    month = (request.GET.get("month") or "ALL").strip()
    strategy = (request.GET.get("strategy") or "ALL").strip().upper()
    try:
        return JsonResponse(
            get_straddle_monthly_report(symbol=symbol, month_filter=month, strategy_filter=strategy)
        )
    except Exception:
        logger.exception("Straddle monthly report failed for %s", symbol)
        return JsonResponse({"status": "error", "error": "Failed to load monthly straddle earnings."}, status=500)


@require_POST
@never_cache
def adv_straddle_monthly_sync_api(request: HttpRequest) -> JsonResponse:
    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = {}
    symbol = (body.get("symbol") or "BANKNIFTY").strip().upper()
    syms = None if symbol == "ALL" else [symbol]
    try:
        res = sync_straddle_daily_decay(symbols=syms, apply=True)
        report = get_straddle_monthly_report(symbol="BANKNIFTY" if symbol == "ALL" else symbol)
        return JsonResponse({"status": "ok", "sync": res, "report": report})
    except Exception:
        logger.exception("Straddle monthly sync failed")
        return JsonResponse({"status": "error", "error": "Failed to sync daily straddle decay."}, status=500)


@require_GET
@never_cache
def adv_straddle_monthly_csv_api(request: HttpRequest) -> HttpResponse:
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    csv_text = export_straddle_decay_csv(symbol=symbol)
    resp = HttpResponse(csv_text, content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="straddle_strangle_earnings_{symbol.lower()}.csv"'
    return resp
