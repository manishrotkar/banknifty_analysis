"""Daily & Month-Wise Short Straddle / Short Strangle Seller Earnings Tracker.

- Reads strictly read-only from `options_store.OptionChainSnapshot` (`isoquant_options`).
- Persists daily records into `straddle_daily_decay` inside the dedicated paper SQLite DB
  (`~/.local/share/isoquant/advanced_paper_portfolio.sqlite3`), zero PostgreSQL schema edits.
- Uses realistic no-look-ahead intraday math: locks ATM / ±1 / ±2 strikes at the day's first
  NSE market-hours snapshot (09:15–15:50 IST) and tracks those exact strikes to the day's
  closing snapshot, also recording intraday high (worst seller drawdown).
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import date, datetime, time as dt_time, timedelta
import io
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from options_store.models import OptionChainSnapshot
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

from .advanced_paper_portfolio import DEFAULT_DB_PATH
from .advanced_strategy_engine import get_lot_sizes

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN_T = dt_time(9, 15)
MARKET_CLOSE_T = dt_time(15, 50)

# Realistic NSE option-selling cost estimate per 1-lot 2-leg intraday round-trip:
# ₹20 * 4 orders (₹80 brokerage) + ~0.10% STT on sell premium + ~0.05% exchange/slippage
BROKERAGE_FLAT_INR = 80.0
STT_AND_SLIPPAGE_RATE = 0.0015

STRATEGY_SPECS = (
    ("ATM_STRADDLE", "ATM Straddle", 0),
    ("STRANGLE_1", "Strangle ±1", 1),
    ("STRANGLE_2", "Strangle ±2", 2),
)


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=20.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS straddle_daily_decay (
            trade_date TEXT NOT NULL,
            trade_month TEXT NOT NULL,
            symbol TEXT NOT NULL,
            expiry_date TEXT NOT NULL,
            strategy_type TEXT NOT NULL,
            strategy_label TEXT NOT NULL,
            lot_size INTEGER NOT NULL,
            open_time_ist TEXT NOT NULL,
            close_time_ist TEXT NOT NULL,
            snapshot_count INTEGER NOT NULL DEFAULT 0,
            open_spot REAL NOT NULL,
            close_spot REAL NOT NULL,
            atm_strike REAL NOT NULL,
            ce_strike REAL NOT NULL,
            pe_strike REAL NOT NULL,
            open_combined REAL NOT NULL,
            close_combined REAL NOT NULL,
            intraday_high_combined REAL NOT NULL,
            intraday_low_combined REAL NOT NULL,
            decay_pts REAL NOT NULL,
            decay_pct REAL NOT NULL,
            seller_gross_inr_1lot REAL NOT NULL,
            est_cost_inr_1lot REAL NOT NULL,
            seller_net_inr_1lot REAL NOT NULL,
            max_adverse_inr_1lot REAL NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (trade_date, symbol, expiry_date, strategy_type)
        );

        CREATE INDEX IF NOT EXISTS idx_sdd_sym_month
            ON straddle_daily_decay(symbol, trade_month DESC, trade_date DESC);
        """
    )
    conn.commit()


def _pick_offset(strikes: list[float], atm: float, offset: int) -> float | None:
    if not strikes:
        return None
    idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - atm))
    t_idx = idx + offset
    if t_idx < 0 or t_idx >= len(strikes):
        return None
    return strikes[t_idx]


def sync_straddle_daily_decay(
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    apply: bool = True,
    db_path: Path | str | None = None,
) -> dict:
    """Compute & store daily Short Straddle / ±1 / ±2 Strangle seller earnings from isoquant_options."""
    target_syms = list(symbols) if symbols else list(SUPPORTED_SYMBOLS)
    lot_sizes = get_lot_sizes()
    now_iso = datetime.now(IST).isoformat()

    upserted = 0
    days_processed = 0

    with _connect(db_path) as conn:
        for sym in target_syms:
            su = str(sym).upper().strip()
            if su not in SUPPORTED_SYMBOLS:
                continue
            lot_sz = int(lot_sizes.get(su, 1))

            # Fetch all market-hours rows for this symbol in one indexed pass
            qs = (
                OptionChainSnapshot.objects.using("options")
                .filter(underlying_symbol=su)
                .values("observed_at", "expiry_date", "strike_price", "option_type", "last_price", "underlying_price")
                .order_by("observed_at")
            )

            # Group by (trade_date, expiry_date) -> {observed_at: {(strike, type): ltp, '_spot': spot}}
            by_day_exp: dict[tuple[str, str], dict[datetime, dict]] = defaultdict(lambda: defaultdict(dict))
            for r in qs.iterator(chunk_size=10000):
                dt_ist = r["observed_at"].astimezone(IST)
                t_only = dt_ist.time()
                if t_only < MARKET_OPEN_T or t_only > MARKET_CLOSE_T:
                    continue
                d_str = dt_ist.strftime("%Y-%m-%d")
                exp_d = r["expiry_date"]
                # Skip already-expired rows
                if exp_d < dt_ist.date():
                    continue
                e_str = exp_d.isoformat()
                slot = by_day_exp[(d_str, e_str)][r["observed_at"]]
                px = float(r["last_price"] or 0.0)
                if px > 0:
                    slot[(float(r["strike_price"]), r["option_type"])] = px
                if r["underlying_price"] is not None:
                    slot["_spot"] = float(r["underlying_price"])

            # For each trade_date, pick the nearest unexpired expiry with >= 2 snapshots
            best_exp_per_day: dict[str, str] = {}
            for d_str, e_str in sorted(by_day_exp.keys()):
                if len(by_day_exp[(d_str, e_str)]) < 2:
                    continue
                if d_str not in best_exp_per_day or e_str < best_exp_per_day[d_str]:
                    best_exp_per_day[d_str] = e_str

            batch = []
            for d_str, e_str in sorted(best_exp_per_day.items()):
                ts_map = by_day_exp[(d_str, e_str)]
                ordered_ts = sorted(ts_map.keys())
                if len(ordered_ts) < 2:
                    continue
                first_ts = ordered_ts[0]
                last_ts = ordered_ts[-1]
                first_slot = ts_map[first_ts]
                last_slot = ts_map[last_ts]

                open_spot = first_slot.get("_spot")
                close_spot = last_slot.get("_spot") or open_spot
                if not open_spot or open_spot <= 0:
                    continue

                strikes_avail = sorted({k for key in first_slot.keys() if isinstance(key, tuple) for k in (key[0],)})
                if not strikes_avail:
                    continue
                atm_k = min(strikes_avail, key=lambda x: abs(x - open_spot))
                days_processed += 1

                for st_type, st_label, off in STRATEGY_SPECS:
                    ce_k = _pick_offset(strikes_avail, atm_k, off)
                    pe_k = _pick_offset(strikes_avail, atm_k, -off)
                    if ce_k is None or pe_k is None:
                        continue

                    series_vals = []
                    for ts in ordered_ts:
                        sl = ts_map[ts]
                        ce_p = sl.get((ce_k, "CE"))
                        pe_p = sl.get((pe_k, "PE"))
                        if ce_p is not None and pe_p is not None and ce_p > 0 and pe_p > 0:
                            series_vals.append((ts, ce_p + pe_p))
                    if len(series_vals) < 2:
                        continue

                    open_ts_v, open_comb = series_vals[0]
                    close_ts_v, close_comb = series_vals[-1]
                    all_c = [v for _, v in series_vals]
                    high_comb = max(all_c)
                    low_comb = min(all_c)

                    # Positive decay_pts = seller profit (premium dropped from open to close)
                    decay_pts = open_comb - close_comb
                    decay_pct = (decay_pts / open_comb * 100.0) if open_comb > 0 else 0.0
                    gross_inr = decay_pts * lot_sz
                    est_cost = BROKERAGE_FLAT_INR + (open_comb * lot_sz * STT_AND_SLIPPAGE_RATE)
                    net_inr = gross_inr - est_cost
                    # Worst intraday spike against seller (negative number when premium rose above entry)
                    max_adv_inr = (open_comb - high_comb) * lot_sz

                    batch.append(
                        (
                            d_str,
                            d_str[:7],
                            su,
                            e_str,
                            st_type,
                            st_label,
                            lot_sz,
                            open_ts_v.astimezone(IST).strftime("%H:%M"),
                            close_ts_v.astimezone(IST).strftime("%H:%M"),
                            len(series_vals),
                            round(open_spot, 2),
                            round(close_spot, 2),
                            atm_k,
                            ce_k,
                            pe_k,
                            round(open_comb, 2),
                            round(close_comb, 2),
                            round(high_comb, 2),
                            round(low_comb, 2),
                            round(decay_pts, 2),
                            round(decay_pct, 2),
                            round(gross_inr, 2),
                            round(est_cost, 2),
                            round(net_inr, 2),
                            round(max_adv_inr, 2),
                            now_iso,
                        )
                    )

            if apply and batch:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO straddle_daily_decay (
                        trade_date, trade_month, symbol, expiry_date, strategy_type, strategy_label,
                        lot_size, open_time_ist, close_time_ist, snapshot_count,
                        open_spot, close_spot, atm_strike, ce_strike, pe_strike,
                        open_combined, close_combined, intraday_high_combined, intraday_low_combined,
                        decay_pts, decay_pct, seller_gross_inr_1lot, est_cost_inr_1lot,
                        seller_net_inr_1lot, max_adverse_inr_1lot, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                upserted += len(batch)

        if apply:
            conn.commit()

    return {
        "status": "ok",
        "applied": bool(apply),
        "symbols_scanned": len(target_syms),
        "days_processed": days_processed,
        "records_upserted": upserted,
    }


def get_straddle_monthly_report(
    symbol: str = "BANKNIFTY",
    *,
    month_filter: str = "ALL",
    strategy_filter: str = "ALL",
    db_path: Path | str | None = None,
) -> dict:
    """Return Month-Wise & Day-by-Day Short Straddle/Strangle seller earnings from SQLite."""
    sym = str(symbol or "BANKNIFTY").upper().strip()
    m_f = str(month_filter or "ALL").strip()
    s_f = str(strategy_filter or "ALL").upper().strip()

    with _connect(db_path) as conn:
        all_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM straddle_daily_decay WHERE symbol = ? ORDER BY trade_date DESC, strategy_type ASC",
                (sym,),
            ).fetchall()
        ]

    months_available = sorted({r["trade_month"] for r in all_rows}, reverse=True)

    # Monthly aggregation per (trade_month, strategy_type)
    by_m_st: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in all_rows:
        if m_f != "ALL" and r["trade_month"] != m_f:
            continue
        if s_f != "ALL" and r["strategy_type"] != s_f:
            continue
        by_m_st[(r["trade_month"], r["strategy_type"])].append(r)

    monthly_rows = []
    for (m_key, st_type), grp in sorted(by_m_st.items(), key=lambda x: (x[0][0], x[0][1]), reverse=True):
        days_n = len(grp)
        wins = sum(1 for x in grp if float(x["seller_net_inr_1lot"]) > 0)
        gross_sum = sum(float(x["seller_gross_inr_1lot"]) for x in grp)
        cost_sum = sum(float(x["est_cost_inr_1lot"]) for x in grp)
        net_sum = sum(float(x["seller_net_inr_1lot"]) for x in grp)
        avg_decay = sum(float(x["decay_pct"]) for x in grp) / days_n if days_n else 0.0
        best_day = max(float(x["seller_net_inr_1lot"]) for x in grp)
        worst_day = min(float(x["seller_net_inr_1lot"]) for x in grp)
        worst_intraday = min(float(x["max_adverse_inr_1lot"]) for x in grp)
        monthly_rows.append(
            {
                "trade_month": m_key,
                "strategy_type": st_type,
                "strategy_label": grp[0]["strategy_label"],
                "lot_size": grp[0]["lot_size"],
                "trading_days": days_n,
                "win_days": wins,
                "win_rate_pct": round(wins / days_n * 100.0, 1) if days_n else 0.0,
                "avg_decay_pct": round(avg_decay, 2),
                "monthly_gross_inr": round(gross_sum, 2),
                "monthly_cost_inr": round(cost_sum, 2),
                "monthly_net_inr": round(net_sum, 2),
                "best_day_inr": round(best_day, 2),
                "worst_day_inr": round(worst_day, 2),
                "worst_intraday_dd_inr": round(worst_intraday, 2),
            }
        )

    # Sort monthly rows newest month first, then ATM_STRADDLE -> STRANGLE_1 -> STRANGLE_2
    st_order = {"ATM_STRADDLE": 0, "STRANGLE_1": 1, "STRANGLE_2": 2}
    monthly_rows.sort(key=lambda r: (r["trade_month"], -st_order.get(r["strategy_type"], 9)), reverse=True)

    # Week-Wise aggregation (ISO Mon-Fri week) per (week_key, strategy_type)
    by_w_st: dict[tuple[str, str], list[dict]] = defaultdict(list)
    week_labels: dict[str, str] = {}
    for r in all_rows:
        if m_f != "ALL" and r["trade_month"] != m_f:
            continue
        if s_f != "ALL" and r["strategy_type"] != s_f:
            continue
        d_obj = date.fromisoformat(r["trade_date"])
        iso_yr, iso_wk, _ = d_obj.isocalendar()
        w_key = f"{iso_yr}-W{iso_wk:02d}"
        if w_key not in week_labels:
            mon = d_obj - timedelta(days=d_obj.weekday())
            fri = mon + timedelta(days=4)
            week_labels[w_key] = f"{w_key} ({mon.strftime('%d %b')}–{fri.strftime('%d %b')})"
        by_w_st[(w_key, r["strategy_type"])].append(r)

    weekly_rows = []
    for (w_key, st_type), grp in by_w_st.items():
        days_n = len(grp)
        wins = sum(1 for x in grp if float(x["seller_net_inr_1lot"]) > 0)
        gross_sum = sum(float(x["seller_gross_inr_1lot"]) for x in grp)
        cost_sum = sum(float(x["est_cost_inr_1lot"]) for x in grp)
        net_sum = sum(float(x["seller_net_inr_1lot"]) for x in grp)
        avg_decay = sum(float(x["decay_pct"]) for x in grp) / days_n if days_n else 0.0
        weekly_rows.append(
            {
                "trade_week": w_key,
                "week_label": week_labels[w_key],
                "strategy_type": st_type,
                "strategy_label": grp[0]["strategy_label"],
                "lot_size": grp[0]["lot_size"],
                "trading_days": days_n,
                "win_days": wins,
                "win_rate_pct": round(wins / days_n * 100.0, 1) if days_n else 0.0,
                "avg_decay_pct": round(avg_decay, 2),
                "weekly_gross_inr": round(gross_sum, 2),
                "weekly_cost_inr": round(cost_sum, 2),
                "weekly_net_inr": round(net_sum, 2),
                "best_day_inr": round(max(float(x["seller_net_inr_1lot"]) for x in grp), 2),
                "worst_day_inr": round(min(float(x["seller_net_inr_1lot"]) for x in grp), 2),
                "worst_intraday_dd_inr": round(min(float(x["max_adverse_inr_1lot"]) for x in grp), 2),
            }
        )
    weekly_rows.sort(key=lambda r: (r["trade_week"], -st_order.get(r["strategy_type"], 9)), reverse=True)

    # Overall summary per strategy across all filtered months
    overall_by_strategy = []
    for st_type, st_label, _ in STRATEGY_SPECS:
        sub = [r for r in all_rows if r["strategy_type"] == st_type and (m_f == "ALL" or r["trade_month"] == m_f)]
        if not sub:
            continue
        n = len(sub)
        wins = sum(1 for x in sub if float(x["seller_net_inr_1lot"]) > 0)
        overall_by_strategy.append(
            {
                "strategy_type": st_type,
                "strategy_label": st_label,
                "days": n,
                "win_rate_pct": round(wins / n * 100.0, 1),
                "total_gross_inr": round(sum(float(x["seller_gross_inr_1lot"]) for x in sub), 2),
                "total_net_inr": round(sum(float(x["seller_net_inr_1lot"]) for x in sub), 2),
                "avg_decay_pct": round(sum(float(x["decay_pct"]) for x in sub) / n, 2),
            }
        )

    daily_filtered = [
        r for r in all_rows
        if (m_f == "ALL" or r["trade_month"] == m_f) and (s_f == "ALL" or r["strategy_type"] == s_f)
    ]

    return {
        "status": "ok",
        "symbol": sym,
        "month_filter": m_f,
        "strategy_filter": s_f,
        "months_available": months_available,
        "overall_by_strategy": overall_by_strategy,
        "monthly": monthly_rows,
        "weekly": weekly_rows,
        "daily": daily_filtered,
    }


def export_straddle_decay_csv(symbol: str = "ALL", db_path: Path | str | None = None) -> str:
    sym = str(symbol or "ALL").upper().strip()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "trade_date", "trade_month", "symbol", "expiry_date", "strategy_type", "strategy_label",
            "lot_size", "open_time_ist", "close_time_ist", "snapshots",
            "open_spot", "close_spot", "atm_strike", "ce_strike", "pe_strike",
            "open_combined", "close_combined", "intraday_high_combined", "intraday_low_combined",
            "decay_pts", "decay_pct", "seller_gross_inr_1lot", "est_cost_inr_1lot",
            "seller_net_inr_1lot", "max_adverse_inr_1lot",
        ]
    )
    with _connect(db_path) as conn:
        if sym != "ALL":
            rows = conn.execute(
                "SELECT * FROM straddle_daily_decay WHERE symbol = ? ORDER BY trade_date DESC, strategy_type ASC",
                (sym,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM straddle_daily_decay ORDER BY trade_date DESC, symbol ASC, strategy_type ASC"
            ).fetchall()
        for r in rows:
            writer.writerow(
                [
                    r["trade_date"], r["trade_month"], r["symbol"], r["expiry_date"],
                    r["strategy_type"], r["strategy_label"], r["lot_size"],
                    r["open_time_ist"], r["close_time_ist"], r["snapshot_count"],
                    r["open_spot"], r["close_spot"], r["atm_strike"], r["ce_strike"], r["pe_strike"],
                    r["open_combined"], r["close_combined"], r["intraday_high_combined"], r["intraday_low_combined"],
                    r["decay_pts"], r["decay_pct"], r["seller_gross_inr_1lot"], r["est_cost_inr_1lot"],
                    r["seller_net_inr_1lot"], r["max_adverse_inr_1lot"],
                ]
            )
    return buf.getvalue()
