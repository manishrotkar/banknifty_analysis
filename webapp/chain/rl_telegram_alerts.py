"""Telegram Alert Dispatcher for ISOQUANT RL Adaptive Brain & Best-Timeframe Matrix.

- Strictly Paper Trading & Manual Alert Notifications ONLY (zero live broker order placement).
- Reuses `chain.telegram_notifier.send_telegram_alert` (@mrquant_bn_alert_bot).
- Sends:
  1. Immediate Actionable Signal Alerts (ENTER LONG / ENTER SHORT / REVERSE / EXIT -> FLAT)
     across all 12 banking scripts (BANKNIFTY + 11 banking stocks).
  2. Best-Timeframe High-Conviction Filter (5m / 15m / 1h / 1d): highlights ONLY scripts whose
     best timeframe satisfies profitability, hit-rate, profit-factor, and move-to-cost filters.
  3. Compact Hourly Adaptive Brain Digest (open HOLD positions + live MTM/SL + today's Hit Rate
     & Net % + autonomous Brain weightages %).
- Deduplicated per closed candle timestamp so repeated runs never spam duplicates.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .telegram_notifier import send_telegram_alert

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_STATE_PATH = Path.home() / ".local/share/isoquant/rl_telegram_alert_state.json"


def _load_state(state_path: Path | str | None = None) -> dict:
    p = Path(state_path) if state_path is not None else DEFAULT_STATE_PATH
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"last_summary_candle": "", "sent_action_keys": []}


def _save_state(state: dict, state_path: Path | str | None = None) -> None:
    p = Path(state_path) if state_path is not None else DEFAULT_STATE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    # Cap dedupe list to last 200 entries
    keys = list(state.get("sent_action_keys") or [])[-200:]
    state["sent_action_keys"] = keys
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")


def extract_best_timeframe_setups(
    board: dict[str, Any],
    *,
    min_hit_rate_pct: float = 50.0,
    min_profit_factor: float = 1.10,
    min_net_pct: float = 0.0,
    min_move_to_cost: float = 2.0,
) -> list[dict[str, Any]]:
    """Filter multi-timeframe (5m/15m/1h/1d) matrix for high-conviction active setups only."""
    brain = (board or {}).get("brain") or {}
    tf_matrix = brain.get("mtf_accuracy") or brain.get("timeframe_matrix") or {}
    raw_syms = tf_matrix.get("rows") or tf_matrix.get("symbols") or []
    if isinstance(raw_syms, dict):
        raw_syms = list(raw_syms.values())

    qualified: list[dict[str, Any]] = []
    for item in raw_syms:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "").upper()
        best_tf = str(item.get("best_timeframe") or "").strip()
        tfs = item.get("timeframes") or {}
        if not sym or not best_tf or best_tf not in tfs:
            continue
        m = tfs[best_tf] or {}
        latest_dir = str(m.get("latest_dir") or "FLAT").upper()
        if latest_dir not in ("LONG", "SHORT"):
            continue
        hit_rate = float(m.get("hit_rate_pct") or 0.0)
        pf = float(m.get("profit_factor") or 0.0)
        net_pct = float(m.get("net_pct") or 0.0)
        m2c = float(m.get("move_to_cost_ratio") or 0.0)
        prob_up = float(m.get("latest_prob_up_pct") or 50.0)

        # Pass if hit_rate >= min_hit_rate_pct OR strong edge (PF >= 1.25 & hit_rate >= 45%)
        hit_ok = (hit_rate >= min_hit_rate_pct) or (pf >= 1.25 and hit_rate >= 45.0)
        if net_pct > min_net_pct and pf >= min_profit_factor and m2c >= min_move_to_cost and hit_ok:
            qualified.append(
                {
                    "symbol": sym,
                    "best_timeframe": best_tf,
                    "direction": latest_dir,
                    "hit_rate_pct": round(hit_rate, 1),
                    "profit_factor": round(pf, 2),
                    "net_pct": round(net_pct, 2),
                    "move_to_cost": round(m2c, 2),
                    "prob_up_pct": round(prob_up, 1),
                    "score": round(float(m.get("score") or net_pct), 2),
                }
            )

    qualified.sort(key=lambda x: (x["score"], x["net_pct"], x["profit_factor"]), reverse=True)
    return qualified


def dispatch_rl_brain_telegram_alerts(
    board: dict[str, Any],
    *,
    force: bool = False,
    send_summary: bool = True,
    state_path: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Dispatch deduplicated Actionable Alerts + Hourly Adaptive Brain & Best-TF Digest to Telegram."""
    if not isinstance(board, dict) or board.get("status") != "ok":
        return {"action_sent": False, "summary_sent": False, "reason": "Board unavailable"}

    state = _load_state(state_path)
    sent_keys = set(state.get("sent_action_keys") or [])
    rows = [r for r in (board.get("rows") or []) if isinstance(r, dict) and r.get("status") == "ok"]
    if not rows:
        return {"action_sent": False, "summary_sent": False, "reason": "No symbol rows"}

    candle_key = str(
        (board.get("data_freshness") or {}).get("futures_completed_candle")
        or rows[0].get("candle_time_ist")
        or rows[0].get("candle_time")
        or ""
    ).strip()

    best_tf_picks = extract_best_timeframe_setups(board)
    best_tf_by_sym = {p["symbol"]: p for p in best_tf_picks}

    # 1. Actionable Trade Alerts (ONLY new ENTER / REVERSE / EXIT actions!)
    new_actions = []
    new_keys = []
    for r in rows:
        na = r.get("next_action") or {}
        if na.get("urgency") != "action":
            continue
        sym = str(r.get("symbol") or "").upper()
        code = str(na.get("code") or "")
        akey = f"{candle_key}|{sym}|{code}"
        if (not force) and (akey in sent_keys):
            continue
        new_actions.append(r)
        new_keys.append(akey)

    action_res = {"sent": False, "reason": "No new actionable signals"}
    if new_actions:
        lines = [
            f"Candle: {candle_key} ({board.get('timeframe', '1h').upper()} Adaptive Brain)",
            "Scope: Equity / Futures / Options Directional Bias (Paper Only)",
            "",
        ]
        for r in new_actions:
            sym = r.get("symbol")
            na = r.get("next_action") or {}
            ref_p = r.get("reference_price")
            sl_p = r.get("suggested_stop_loss")
            conf = r.get("confidence_pct")
            adp = r.get("adaptive") or {}
            ev_pct = adp.get("expected_ev_pct")
            ind = r.get("indicators") or {}
            buildup = ind.get("fut_buildup") or "—"
            drivers = ", ".join((adp.get("top_drivers") or [])[:2])
            bt = best_tf_by_sym.get(sym)
            bt_note = (
                f" | Best-TF {bt['best_timeframe'].upper()} {bt['direction']} (HR {bt['hit_rate_pct']}%, PF {bt['profit_factor']})"
                if bt
                else ""
            )
            sl_str = f"₹{sl_p}" if sl_p is not None else (
                f"₹{r.get('triggered_sl_price')} (HIT)" if r.get("sl_triggered") and r.get("triggered_sl_price") else "—"
            )
            reason_line = f"  Reason: {r.get('decision_reason')}" if r.get("sl_triggered") else f"  Drivers: {drivers or '—'}"
            lines.append(
                f"• {sym}: {na.get('label')} @ ₹{ref_p} | SL: {sl_str}\n"
                f"  Conf: {conf}% | EV: {ev_pct:+.3f}% | {buildup}{bt_note}\n"
                f"{reason_line}"
            )
        action_res = send_telegram_alert(
            f"⚡ RL BRAIN ACTIONABLE ALERT ({len(new_actions)} Signal{'s' if len(new_actions) > 1 else ''})",
            "\n".join(lines),
            force=force,
            db_path=db_path,
        )
        if action_res.get("sent"):
            sent_keys.update(new_keys)
            state["sent_action_keys"] = list(sent_keys)

    # 2. Compact Hourly Adaptive Brain Digest + Best-Timeframe (5m/15m/1h/1d) High-Conviction Picks
    summary_res = {"sent": False, "reason": "Already sent for this candle"}
    should_send_summary = send_summary and (force or (candle_key and state.get("last_summary_candle") != candle_key))
    if should_send_summary:
        holds = [r for r in rows if r.get("target_signal") in ("LONG", "SHORT")]
        brain = board.get("brain") or {}
        gw = brain.get("group_weights_pct") or {}
        acc = board.get("accuracy") or {}
        daily_list = acc.get("daily") or []
        today_stat = daily_list[0] if daily_list else {}
        nxt = board.get("next_close") or {}

        s_lines = [
            f"Closed Bar: {candle_key} | Next Close: {nxt.get('next_close_ist', '—')}",
        ]
        if today_stat:
            s_lines.append(
                f"Today ({today_stat.get('date')}): {today_stat.get('hits', 0)}/{today_stat.get('active_trades', 0)} hits "
                f"({today_stat.get('hit_rate_pct', 0)}%) | Net {today_stat.get('net_pct', 0):+.2f}% "
                f"(Portf {today_stat.get('portfolio_net_pct', 0):+.2f}%)"
            )
        if gw:
            w_txt = " · ".join(f"{k.split(' ')[0]} {v:.1f}%" for k, v in list(gw.items())[:4])
            s_lines.append(f"Brain Weights: {w_txt}")

        s_lines.append("")
        if holds:
            s_lines.append(f"Open Positions ({len(holds)}):")
            for r in holds[:6]:
                mtm = float(r.get("mtm_pnl_pct") or 0.0)
                sl_v = r.get("suggested_stop_loss")
                entry_p = r.get("active_entry_price") or r.get("reference_price")
                ltp_p = r.get("live_price") or r.get("reference_price")
                sl_warn = ""
                if sl_v is not None and ltp_p is not None:
                    if (r.get("target_signal") == "LONG" and float(ltp_p) <= float(sl_v)) or (
                        r.get("target_signal") == "SHORT" and float(ltp_p) >= float(sl_v)
                    ):
                        sl_warn = " ⚠️SL BREACHED LIVE"
                s_lines.append(
                    f"• {r['symbol']} {r['target_signal']} | Entry ₹{entry_p} → LTP ₹{ltp_p} "
                    f"(MTM {mtm:+.2f}%, SL ₹{sl_v if sl_v is not None else '—'}){sl_warn}"
                )
        else:
            s_lines.append("Open Positions: 0 (All 12 FLAT — avoiding choppy noise)")

        s_lines.append("")
        if best_tf_picks:
            s_lines.append(f"Best-TF Qualified Setups (5m/15m/1h/1d · HR≥50% · PF≥1.10):")
            for p in best_tf_picks[:6]:
                s_lines.append(
                    f"• {p['symbol']} [{p['best_timeframe'].upper()}] {p['direction']} | "
                    f"HR {p['hit_rate_pct']}% · PF {p['profit_factor']} · Net {p['net_pct']:+.2f}% · M/C {p['move_to_cost']}x"
                )
        else:
            s_lines.append("Best-TF Scanner (5m/15m/1h/1d): No script meets strict HR+PF+Net filters right now.")

        summary_res = send_telegram_alert(
            f"🧠 RL ADAPTIVE BRAIN HOURLY DIGEST ({len(holds)} Active | {len(best_tf_picks)} Best-TF)",
            "\n".join(s_lines),
            force=force,
            db_path=db_path,
        )
        if summary_res.get("sent"):
            state["last_summary_candle"] = candle_key

    state["updated_at"] = datetime.now(IST).isoformat()
    _save_state(state, state_path)

    return {
        "candle_key": candle_key,
        "actionable_count": len(new_actions),
        "best_tf_count": len(best_tf_picks),
        "best_tf_picks": best_tf_picks,
        "action_sent": bool(action_res.get("sent")),
        "action_reason": action_res.get("reason"),
        "summary_sent": bool(summary_res.get("sent")),
        "summary_reason": summary_res.get("reason"),
    }
