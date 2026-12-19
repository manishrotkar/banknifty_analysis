"""Dedicated SQLite Paper Trading Portfolio & Live P&L Tracker (Equity, Futures, Options).

- 100% manual paper trading & simulation only (zero broker order placement).
- Uses an isolated SQLite database (`~/.local/share/isoquant/advanced_paper_portfolio.sqlite3`)
  so no existing PostgreSQL schema is modified.
- Streams read-only live prices via FyersModel.quotes() with 5s cache and automatic
  fallback to latest local DB prices when offline or after market hours.
- Enforces NSE Equity Intraday auto square-off at 15:15 IST while keeping Equity Carry,
  Futures, and Options open until manual close, SL/Target hit, or contract expiry.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, time as dt_time
import io
import os
from pathlib import Path
import sqlite3
import threading
import time
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fyers_apiv3 import fyersModel

from options_store.models import OptionChainSnapshot
from prediction_store.models import (
    PredictionFutureCandle1m,
    PredictionFutureContract,
)
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

from .advanced_strategy_engine import get_lot_sizes
from .equity_history_store import get_latest_equity_quote
from .fyers_client import SYMBOL_MAP, _wait_for_fyers_request_slot

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DB_PATH = Path.home() / ".local/share/isoquant/advanced_paper_portfolio.sqlite3"
FYERS_PROJECT_ROOT = Path("/home/manish/trading_project")

SEGMENTS = ("EQUITY", "FUTURE", "OPTION")
SIDES = ("BUY", "SELL")
PRODUCTS = ("INTRADAY", "CARRY")
SL_TARGET_MODES = ("SCRIP_WISE", "COMBINED", "BOTH")
SCOPES = ("ALL", "EQUITY", "FUTURE", "OPTION")

_QUOTE_CACHE_LOCK = threading.Lock()
_QUOTE_CACHE: dict[str, tuple[float, dict]] = {}
_QUOTE_CACHE_TTL_SEC = 5.0
_SNAPSHOT_MIN_INTERVAL_SEC = 30.0


# ---------------------------------------------------------------------------
# SQLite Schema & Connection Helpers
# ---------------------------------------------------------------------------


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS paper_positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment TEXT NOT NULL,
            underlying TEXT NOT NULL,
            contract_symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            product TEXT NOT NULL DEFAULT 'CARRY',
            lots INTEGER NOT NULL DEFAULT 1,
            lot_size INTEGER NOT NULL DEFAULT 1,
            qty INTEGER NOT NULL DEFAULT 1,
            strike REAL,
            option_type TEXT DEFAULT '',
            expiry_date TEXT DEFAULT '',
            entry_price REAL NOT NULL,
            last_price REAL NOT NULL,
            prev_close REAL,
            scrip_change_pct REAL DEFAULT 0.0,
            pnl_inr REAL DEFAULT 0.0,
            pnl_pct REAL DEFAULT 0.0,
            sl_price REAL,
            sl_pct REAL,
            target_price REAL,
            target_pct REAL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            close_price REAL,
            close_reason TEXT DEFAULT '',
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            updated_at TEXT NOT NULL,
            notes TEXT DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_paper_pos_status_seg
            ON paper_positions(status, segment);

        CREATE TABLE IF NOT EXISTS paper_pnl_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at TEXT NOT NULL,
            open_count INTEGER NOT NULL DEFAULT 0,
            equity_pnl_inr REAL NOT NULL DEFAULT 0.0,
            equity_pnl_pct REAL NOT NULL DEFAULT 0.0,
            future_pnl_inr REAL NOT NULL DEFAULT 0.0,
            future_pnl_pct REAL NOT NULL DEFAULT 0.0,
            option_pnl_inr REAL NOT NULL DEFAULT 0.0,
            option_pnl_pct REAL NOT NULL DEFAULT 0.0,
            total_unrealized_inr REAL NOT NULL DEFAULT 0.0,
            total_realized_inr REAL NOT NULL DEFAULT 0.0,
            total_pnl_inr REAL NOT NULL DEFAULT 0.0,
            total_pnl_pct REAL NOT NULL DEFAULT 0.0,
            deployed_capital REAL NOT NULL DEFAULT 0.0,
            source TEXT NOT NULL DEFAULT 'DB_FALLBACK'
        );

        CREATE INDEX IF NOT EXISTS idx_paper_snap_time
            ON paper_pnl_snapshots(recorded_at);

        CREATE TABLE IF NOT EXISTS paper_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            sl_target_mode TEXT NOT NULL DEFAULT 'BOTH',
            combined_sl_inr REAL,
            combined_sl_pct REAL,
            combined_target_inr REAL,
            combined_target_pct REAL,
            combined_scope TEXT NOT NULL DEFAULT 'ALL',
            equity_sqoff_time TEXT NOT NULL DEFAULT '15:15',
            updated_at TEXT NOT NULL
        );
        """
    )
    now_iso = datetime.now(IST).isoformat()
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_settings
            (id, sl_target_mode, combined_sl_inr, combined_sl_pct, combined_target_inr,
             combined_target_pct, combined_scope, equity_sqoff_time, updated_at)
        VALUES (1, 'BOTH', NULL, NULL, NULL, NULL, 'ALL', '15:15', ?)
        """,
        (now_iso,),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Read-Only Live Quotes (Fyers API v3 + Local DB Fallback)
# ---------------------------------------------------------------------------


def resolve_contract_symbol(segment: str, underlying: str, contract_symbol: str = "", expiry_date: str = "") -> tuple[str, str, int]:
    """Resolve exact Fyers symbol, expiry_date, and lot_size for EQUITY/FUTURE/OPTION."""
    seg = str(segment).upper().strip()
    sym = str(underlying).upper().strip()
    lots_map = get_lot_sizes()

    if seg == "EQUITY":
        if sym == "BANKNIFTY":
            raise ValueError("BANKNIFTY is an index and cannot be traded in Cash EQUITY segment; use FUTURE or OPTION.")
        fyers_sym = SYMBOL_MAP.get(sym) or f"NSE:{sym}-EQ"
        return fyers_sym, "", 1

    if seg == "FUTURE":
        lot_sz = lots_map.get(sym, 1)
        if contract_symbol:
            return contract_symbol.strip().upper(), expiry_date, lot_sz
        qs = PredictionFutureContract.objects.using("prediction").filter(
            underlying__symbol=sym, is_active=True
        ).order_by("expiry_date")
        chosen = None
        if expiry_date:
            chosen = qs.filter(expiry_date=expiry_date).first()
        if chosen is None:
            chosen = qs.filter(is_current=True).first() or qs.first()
        if chosen is not None:
            return chosen.provider_symbol or chosen.symbol, chosen.expiry_date.isoformat(), int(chosen.lot_size or lot_sz)
        raise ValueError(f"No active futures contract found for {sym}.")

    if seg == "OPTION":
        lot_sz = lots_map.get(sym, 1)
        if not contract_symbol:
            raise ValueError("contract_symbol (e.g. NSE:BANKNIFTY26DEC64000CE) is required for OPTION positions.")
        return contract_symbol.strip().upper(), expiry_date, lot_sz

    raise ValueError(f"Unsupported segment: {segment}")


def _db_fallback_quote(contract_symbol: str, segment: str, underlying: str) -> dict | None:
    """Read-only fallback to latest local DB candle / option snapshot when Fyers live quote is unavailable."""
    seg = str(segment).upper()
    sym = str(underlying).upper()
    if seg == "OPTION":
        row = (
            OptionChainSnapshot.objects.using("options")
            .filter(option_symbol=contract_symbol)
            .order_by("-observed_at")
            .values("last_price", "underlying_price", "observed_at")
            .first()
        )
        if row and row["last_price"] is not None:
            lp = float(row["last_price"])
            return {"lp": lp, "prev_close": lp, "chp": 0.0, "source": "DB_FALLBACK"}
        return None

    if seg == "EQUITY":
        eq_q = get_latest_equity_quote(sym)
        if eq_q is not None:
            return eq_q

    # FUTURE (or EQUITY if equity DB not populated yet) fallback from latest 1m futures candle
    c1m = (
        PredictionFutureCandle1m.objects.using("prediction")
        .filter(contract__underlying__symbol=sym, contract__is_current=True)
        .order_by("-timestamp")
        .values("close", "open", "timestamp")
        .first()
    )
    if c1m and c1m["close"] is not None:
        lp = float(c1m["close"])
        prev = float(c1m["open"] or lp)
        chp = round((lp - prev) / prev * 100.0, 2) if prev > 0 else 0.0
        return {"lp": lp, "prev_close": prev, "chp": chp, "source": "DB_FALLBACK"}
    return None


def fetch_live_quotes_readonly(symbols_meta: list[tuple[str, str, str]]) -> tuple[dict[str, dict], str]:
    """Fetch read-only live quotes for [(contract_symbol, segment, underlying), ...] via Fyers quotes().

    Returns (quotes_by_symbol, primary_source). Never places orders or modifies broker state.
    """
    unique_syms = []
    seen = set()
    for c_sym, seg, und in symbols_meta:
        cs = str(c_sym).strip().upper()
        if cs and cs not in seen:
            seen.add(cs)
            unique_syms.append((cs, seg, und))

    if not unique_syms:
        return {}, "DB_FALLBACK"

    now_t = time.time()
    result: dict[str, dict] = {}
    missing: list[tuple[str, str, str]] = []

    with _QUOTE_CACHE_LOCK:
        for cs, seg, und in unique_syms:
            cached = _QUOTE_CACHE.get(cs)
            if cached and (now_t - cached[0]) <= _QUOTE_CACHE_TTL_SEC:
                result[cs] = dict(cached[1])
            else:
                missing.append((cs, seg, und))

    live_used = any(v.get("source") == "FYERS_LIVE" for v in result.values())

    if missing:
        try:
            load_dotenv(FYERS_PROJECT_ROOT / ".env", override=False)
            client_id = os.getenv("FYERS_APP_ID")
            access_file = FYERS_PROJECT_ROOT / "access.txt"
            token = access_file.read_text(encoding="utf-8").strip() if access_file.exists() else ""
            if client_id and token:
                fyers = fyersModel.FyersModel(client_id=client_id, token=token, log_path=None)
                # Fyers quotes() supports up to 50 comma-separated symbols per request
                for i in range(0, len(missing), 45):
                    chunk = missing[i : i + 45]
                    sym_str = ",".join(cs for cs, _, _ in chunk)
                    _wait_for_fyers_request_slot()
                    resp = fyers.quotes({"symbols": sym_str})
                    if isinstance(resp, dict) and resp.get("s") == "ok" and resp.get("d"):
                        live_used = True
                        for item in resp["d"]:
                            n_sym = str(item.get("n") or "").upper()
                            v = item.get("v") or {}
                            lp = v.get("lp")
                            if lp is None or float(lp) <= 0:
                                continue
                            q_obj = {
                                "lp": float(lp),
                                "prev_close": float(v.get("prev_close_price") or lp),
                                "ch": float(v.get("ch") or 0.0),
                                "chp": round(float(v.get("chp") or 0.0), 2),
                                "bid": float(v.get("bid") or lp),
                                "ask": float(v.get("ask") or lp),
                                "high": float(v.get("high_price") or lp),
                                "low": float(v.get("low_price") or lp),
                                "volume": int(v.get("volume") or 0),
                                "source": "FYERS_LIVE",
                            }
                            result[n_sym] = q_obj
                            with _QUOTE_CACHE_LOCK:
                                _QUOTE_CACHE[n_sym] = (time.time(), dict(q_obj))
        except Exception:
            pass

    # Fallback for any symbol not returned by Fyers live quotes
    for cs, seg, und in unique_syms:
        if cs not in result:
            fb = _db_fallback_quote(cs, seg, und)
            if fb is not None:
                result[cs] = fb

    return result, ("FYERS_LIVE" if live_used else "DB_FALLBACK")


# ---------------------------------------------------------------------------
# Portfolio CRUD, Settings, SL/Target & Auto Square-Off Engine
# ---------------------------------------------------------------------------


def get_portfolio_settings(db_path: Path | str | None = None) -> dict:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM paper_settings WHERE id = 1").fetchone()
        return dict(row)


def update_portfolio_settings(
    *,
    sl_target_mode: str | None = None,
    combined_sl_inr: float | None = None,
    combined_sl_pct: float | None = None,
    combined_target_inr: float | None = None,
    combined_target_pct: float | None = None,
    combined_scope: str | None = None,
    clear_combined: bool = False,
    db_path: Path | str | None = None,
) -> dict:
    cur = get_portfolio_settings(db_path=db_path)
    mode = (sl_target_mode or cur["sl_target_mode"]).upper().strip()
    if mode not in SL_TARGET_MODES:
        raise ValueError(f"Unsupported sl_target_mode: {mode}")
    scope = (combined_scope or cur["combined_scope"]).upper().strip()
    if scope not in SCOPES:
        raise ValueError(f"Unsupported combined_scope: {scope}")

    if clear_combined:
        c_sl_inr = c_sl_pct = c_tg_inr = c_tg_pct = None
    else:
        c_sl_inr = abs(float(combined_sl_inr)) if combined_sl_inr not in (None, "") else None
        c_sl_pct = abs(float(combined_sl_pct)) if combined_sl_pct not in (None, "") else None
        c_tg_inr = abs(float(combined_target_inr)) if combined_target_inr not in (None, "") else None
        c_tg_pct = abs(float(combined_target_pct)) if combined_target_pct not in (None, "") else None

    now_iso = datetime.now(IST).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE paper_settings
            SET sl_target_mode = ?, combined_sl_inr = ?, combined_sl_pct = ?,
                combined_target_inr = ?, combined_target_pct = ?,
                combined_scope = ?, updated_at = ?
            WHERE id = 1
            """,
            (mode, c_sl_inr, c_sl_pct, c_tg_inr, c_tg_pct, scope, now_iso),
        )
        conn.commit()
    return get_portfolio_settings(db_path=db_path)


def add_paper_position(
    *,
    segment: str,
    underlying: str,
    side: str,
    lots: int = 1,
    contract_symbol: str = "",
    product: str | None = None,
    strike: float | None = None,
    option_type: str = "",
    expiry_date: str = "",
    entry_price: float | None = None,
    sl_price: float | None = None,
    sl_pct: float | None = None,
    target_price: float | None = None,
    target_pct: float | None = None,
    notes: str = "",
    now_dt: datetime | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Open a simulated manual paper position (EQUITY, FUTURE, or OPTION) in SQLite."""
    seg = str(segment).upper().strip()
    und = str(underlying).upper().strip()
    sd = str(side).upper().strip()
    if seg not in SEGMENTS:
        raise ValueError(f"Unsupported segment: {segment}")
    if und not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {underlying}")
    if sd not in SIDES:
        raise ValueError(f"Unsupported side: {side}")

    n_lots = max(1, int(lots))
    c_sym, exp_str, lot_sz = resolve_contract_symbol(seg, und, contract_symbol=contract_symbol, expiry_date=expiry_date)
    qty = n_lots * lot_sz

    # Default product: INTRADAY for Equity (auto sq-off at 15:15 unless CARRY chosen), CARRY for F&O
    if product:
        prod = str(product).upper().strip()
        if prod not in PRODUCTS:
            raise ValueError(f"Unsupported product: {product}")
    else:
        prod = "INTRADAY" if seg == "EQUITY" else "CARRY"

    prev_close = None
    scrip_chg = 0.0
    if entry_price is None or float(entry_price) <= 0:
        quotes, _ = fetch_live_quotes_readonly([(c_sym, seg, und)])
        q = quotes.get(c_sym)
        if not q or float(q.get("lp") or 0.0) <= 0:
            raise ValueError(f"Could not fetch live or fallback price for {c_sym}; provide entry_price.")
        ep = float(q["lp"])
        prev_close = float(q.get("prev_close") or ep)
        scrip_chg = float(q.get("chp") or 0.0)
    else:
        ep = float(entry_price)
        prev_close = ep

    sl_px = float(sl_price) if sl_price not in (None, "") else None
    sl_p = abs(float(sl_pct)) if sl_pct not in (None, "") else None
    tg_px = float(target_price) if target_price not in (None, "") else None
    tg_p = abs(float(target_pct)) if target_pct not in (None, "") else None

    now_ist = (now_dt or datetime.now(IST)).astimezone(IST)
    now_iso = now_ist.isoformat()

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO paper_positions (
                segment, underlying, contract_symbol, side, product,
                lots, lot_size, qty, strike, option_type, expiry_date,
                entry_price, last_price, prev_close, scrip_change_pct,
                pnl_inr, pnl_pct, sl_price, sl_pct, target_price, target_pct,
                status, opened_at, updated_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
            """,
            (
                seg, und, c_sym, sd, prod,
                n_lots, lot_sz, qty,
                float(strike) if strike not in (None, "") else None,
                str(option_type or "").upper().strip(),
                exp_str,
                round(ep, 2), round(ep, 2), round(prev_close, 2), round(scrip_chg, 2),
                sl_px, sl_p, tg_px, tg_p,
                now_iso, now_iso, str(notes or "")[:240],
            ),
        )
        pos_id = cur.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (pos_id,)).fetchone()
        return dict(row)


def update_position_sl_target(
    position_id: int,
    *,
    sl_price: float | None = None,
    sl_pct: float | None = None,
    target_price: float | None = None,
    target_pct: float | None = None,
    db_path: Path | str | None = None,
) -> dict:
    now_iso = datetime.now(IST).isoformat()
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (int(position_id),)).fetchone()
        if row is None:
            raise ValueError(f"Position {position_id} not found.")
        conn.execute(
            """
            UPDATE paper_positions
            SET sl_price = ?, sl_pct = ?, target_price = ?, target_pct = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                float(sl_price) if sl_price not in (None, "") else None,
                abs(float(sl_pct)) if sl_pct not in (None, "") else None,
                float(target_price) if target_price not in (None, "") else None,
                abs(float(target_pct)) if target_pct not in (None, "") else None,
                now_iso,
                int(position_id),
            ),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (int(position_id),)).fetchone()
        return dict(updated)


def close_paper_position(
    position_id: int,
    *,
    close_price: float | None = None,
    status: str = "CLOSED",
    close_reason: str = "Closed manually",
    now_dt: datetime | None = None,
    db_path: Path | str | None = None,
) -> dict:
    now_iso = (now_dt or datetime.now(IST)).astimezone(IST).isoformat()
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (int(position_id),)).fetchone()
        if row is None:
            raise ValueError(f"Position {position_id} not found.")
        if row["status"] != "OPEN":
            return dict(row)

        cp = float(close_price) if (close_price is not None and float(close_price) > 0) else float(row["last_price"])
        sign = 1.0 if row["side"] == "BUY" else -1.0
        ep = float(row["entry_price"])
        qty = int(row["qty"])
        pnl_inr = round(sign * (cp - ep) * qty, 2)
        pnl_pct = round(sign * (cp - ep) / ep * 100.0, 2) if ep > 0 else 0.0

        conn.execute(
            """
            UPDATE paper_positions
            SET last_price = ?, close_price = ?, pnl_inr = ?, pnl_pct = ?,
                status = ?, close_reason = ?, closed_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (round(cp, 2), round(cp, 2), pnl_inr, pnl_pct, status, close_reason, now_iso, now_iso, int(position_id)),
        )
        conn.commit()
        closed = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (int(position_id),)).fetchone()
        return dict(closed)


def delete_paper_position(position_id: int, db_path: Path | str | None = None) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM paper_positions WHERE id = ?", (int(position_id),))
        conn.commit()
        return cur.rowcount > 0


def _compute_position_capital(row: dict) -> float:
    """Deployed capital / margin proxy for % P&L denominator."""
    notional = abs(float(row["entry_price"]) * int(row["qty"]))
    if row["segment"] == "OPTION" and row["side"] == "BUY":
        return max(1.0, notional)
    if row["segment"] == "EQUITY":
        return max(1.0, notional)
    # Futures & Short Options use ~20% margin proxy
    return max(1.0, notional * 0.20)


def _check_equity_1515_sqoff(row: dict, now_ist: datetime) -> bool:
    """Auto square-off ONLY for EQUITY + INTRADAY at or after 15:15 IST (never F&O or Equity CARRY)."""
    if row["segment"] != "EQUITY" or row["product"] != "INTRADAY":
        return False
    opened = datetime.fromisoformat(row["opened_at"]).astimezone(IST)
    if now_ist.date() > opened.date():
        return True
    return now_ist.time() >= dt_time(15, 15)


def _check_fno_expiry(row: dict, now_ist: datetime) -> bool:
    """Expire F&O contracts only after expiry_date 15:30 IST."""
    if row["segment"] not in ("FUTURE", "OPTION"):
        return False
    exp_str = str(row.get("expiry_date") or "").strip()
    if not exp_str:
        return False
    try:
        exp_d = date.fromisoformat(exp_str)
    except ValueError:
        return False
    exp_dt = datetime(exp_d.year, exp_d.month, exp_d.day, 15, 30, tzinfo=IST)
    return now_ist >= exp_dt


def _check_scrip_sl_target(row: dict, ltp: float, pnl_pct: float) -> tuple[str, str] | None:
    side = row["side"]
    sl_px = row.get("sl_price")
    sl_pct = row.get("sl_pct")
    tg_px = row.get("target_price")
    tg_pct = row.get("target_pct")

    if sl_px is not None:
        if (side == "BUY" and ltp <= float(sl_px)) or (side == "SELL" and ltp >= float(sl_px)):
            return ("SL_HIT", f"Scrip SL price ₹{sl_px} hit at LTP ₹{ltp:.2f}")
    if sl_pct is not None and pnl_pct <= -abs(float(sl_pct)):
        return ("SL_HIT", f"Scrip SL -{abs(float(sl_pct)):.2f}% hit (P&L {pnl_pct:+.2f}%)")

    if tg_px is not None:
        if (side == "BUY" and ltp >= float(tg_px)) or (side == "SELL" and ltp <= float(tg_px)):
            return ("TARGET_HIT", f"Scrip Target price ₹{tg_px} hit at LTP ₹{ltp:.2f}")
    if tg_pct is not None and pnl_pct >= abs(float(tg_pct)):
        return ("TARGET_HIT", f"Scrip Target +{abs(float(tg_pct)):.2f}% hit (P&L {pnl_pct:+.2f}%)")
    return None


def refresh_and_evaluate_portfolio(
    *,
    segment_filter: str = "ALL",
    quotes_override: dict[str, dict] | None = None,
    record_snapshot: bool = True,
    force_snapshot: bool = False,
    now_dt: datetime | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Update all OPEN positions with live quotes, enforce 15:15 Equity Intraday sq-off & SL/Target,
    store live P&L snapshot in SQLite, and return per-segment & total P&L breakdown."""
    now_ist = (now_dt or datetime.now(IST)).astimezone(IST)
    now_iso = now_ist.isoformat()
    seg_f = str(segment_filter or "ALL").upper().strip()
    if seg_f not in SCOPES:
        seg_f = "ALL"

    settings = get_portfolio_settings(db_path=db_path)

    with _connect(db_path) as conn:
        all_rows = [dict(r) for r in conn.execute("SELECT * FROM paper_positions ORDER BY id DESC").fetchall()]
        open_rows = [r for r in all_rows if r["status"] == "OPEN"]

        if quotes_override is not None:
            quotes = {k.upper(): v for k, v in quotes_override.items()}
            quote_source = "LIVE_OVERRIDE"
        else:
            symbols_meta = [(r["contract_symbol"], r["segment"], r["underlying"]) for r in open_rows]
            quotes, quote_source = fetch_live_quotes_readonly(symbols_meta)

        auto_events = []

        # Step 1: Update live prices, check 15:15 Equity Intraday sq-off, F&O expiry, and Scrip-Wise SL/Target
        for r in open_rows:
            q = quotes.get(r["contract_symbol"].upper())
            ltp = float(q["lp"]) if (q and float(q.get("lp") or 0.0) > 0) else float(r["last_price"])
            prev_c = float(q.get("prev_close") or r["prev_close"] or ltp) if q else float(r["prev_close"] or ltp)
            scrip_chp = (
                float(q["chp"])
                if (q and q.get("chp") is not None)
                else (round((ltp - prev_c) / prev_c * 100.0, 2) if prev_c > 0 else 0.0)
            )

            sign = 1.0 if r["side"] == "BUY" else -1.0
            ep = float(r["entry_price"])
            qty = int(r["qty"])
            pnl_inr = round(sign * (ltp - ep) * qty, 2)
            pnl_pct = round(sign * (ltp - ep) / ep * 100.0, 2) if ep > 0 else 0.0

            r["last_price"] = round(ltp, 2)
            r["prev_close"] = round(prev_c, 2)
            r["scrip_change_pct"] = round(scrip_chp, 2)
            r["pnl_inr"] = pnl_inr
            r["pnl_pct"] = pnl_pct

            close_trigger = None
            if _check_equity_1515_sqoff(r, now_ist):
                close_trigger = ("AUTO_SQOFF_1515", "Auto square-off at 15:15 IST (Equity Intraday)")
            elif _check_fno_expiry(r, now_ist):
                close_trigger = ("EXPIRED", f"Contract expired on {r['expiry_date']} 15:30 IST")
            elif settings["sl_target_mode"] in ("SCRIP_WISE", "BOTH"):
                close_trigger = _check_scrip_sl_target(r, ltp, pnl_pct)

            if close_trigger:
                new_status, reason = close_trigger
                r["status"] = new_status
                r["close_price"] = round(ltp, 2)
                r["close_reason"] = reason
                r["closed_at"] = now_iso
                auto_events.append(f"{r['contract_symbol']}: {reason}")
                conn.execute(
                    """
                    UPDATE paper_positions
                    SET last_price=?, prev_close=?, scrip_change_pct=?, pnl_inr=?, pnl_pct=?,
                        status=?, close_price=?, close_reason=?, closed_at=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        r["last_price"], r["prev_close"], r["scrip_change_pct"], pnl_inr, pnl_pct,
                        new_status, r["close_price"], reason, now_iso, now_iso, r["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE paper_positions
                    SET last_price=?, prev_close=?, scrip_change_pct=?, pnl_inr=?, pnl_pct=?, updated_at=?
                    WHERE id=?
                    """,
                    (r["last_price"], r["prev_close"], r["scrip_change_pct"], pnl_inr, pnl_pct, now_iso, r["id"]),
                )

        # Step 2: Check Combined Portfolio SL & Target (if enabled)
        still_open = [r for r in all_rows if r["status"] == "OPEN"]
        if settings["sl_target_mode"] in ("COMBINED", "BOTH") and still_open:
            scope = settings.get("combined_scope") or "ALL"
            scoped = [r for r in still_open if scope == "ALL" or r["segment"] == scope]
            if scoped:
                comb_pnl = sum(float(r["pnl_inr"]) for r in scoped)
                comb_cap = sum(_compute_position_capital(r) for r in scoped)
                comb_pct = (comb_pnl / comb_cap * 100.0) if comb_cap > 0 else 0.0

                comb_trigger = None
                c_sl_inr = settings.get("combined_sl_inr")
                c_sl_pct = settings.get("combined_sl_pct")
                c_tg_inr = settings.get("combined_target_inr")
                c_tg_pct = settings.get("combined_target_pct")

                if c_sl_inr is not None and comb_pnl <= -abs(float(c_sl_inr)):
                    comb_trigger = ("COMBINED_SL_HIT", f"Combined SL -₹{abs(float(c_sl_inr)):,.0f} breached (MTM ₹{comb_pnl:,.2f})")
                elif c_sl_pct is not None and comb_pct <= -abs(float(c_sl_pct)):
                    comb_trigger = ("COMBINED_SL_HIT", f"Combined SL -{abs(float(c_sl_pct)):.2f}% breached (MTM {comb_pct:+.2f}%)")
                elif c_tg_inr is not None and comb_pnl >= abs(float(c_tg_inr)):
                    comb_trigger = ("COMBINED_TARGET_HIT", f"Combined Target +₹{abs(float(c_tg_inr)):,.0f} reached (MTM ₹{comb_pnl:,.2f})")
                elif c_tg_pct is not None and comb_pct >= abs(float(c_tg_pct)):
                    comb_trigger = ("COMBINED_TARGET_HIT", f"Combined Target +{abs(float(c_tg_pct)):.2f}% reached (MTM {comb_pct:+.2f}%)")

                if comb_trigger:
                    c_status, c_reason = comb_trigger
                    auto_events.append(f"COMBINED ({scope}): {c_reason}")
                    for r in scoped:
                        r["status"] = c_status
                        r["close_price"] = r["last_price"]
                        r["close_reason"] = c_reason
                        r["closed_at"] = now_iso
                        conn.execute(
                            """
                            UPDATE paper_positions
                            SET status=?, close_price=?, close_reason=?, closed_at=?, updated_at=?
                            WHERE id=?
                            """,
                            (c_status, r["close_price"], c_reason, now_iso, now_iso, r["id"]),
                        )

        # Step 3: Enrich rows & aggregate Separate Segment, Product & Total P&L (₹ and %)
        for r in all_rows:
            ep = float(r["entry_price"] or 0.0)
            lp = float(r["last_price"] or ep)
            pc = float(r["prev_close"] or ep)
            qty = int(r["qty"] or 0)
            sign = 1.0 if r["side"] == "BUY" else -1.0
            r["scrip_change_inr"] = round(lp - pc, 2)
            r["invested_inr"] = round(abs(ep * qty), 2)
            r["current_inr"] = round(abs(lp * qty), 2)
            r["days_pnl_inr"] = round(sign * (lp - pc) * qty, 2) if r["status"] == "OPEN" else 0.0
            r["days_pnl_pct"] = round(sign * (lp - pc) / pc * 100.0, 2) if (r["status"] == "OPEN" and pc > 0) else 0.0

        def _seg_stats(rows_subset: list[dict]) -> dict:
            unr = sum(float(r["pnl_inr"]) for r in rows_subset if r["status"] == "OPEN")
            real = sum(float(r["pnl_inr"]) for r in rows_subset if r["status"] != "OPEN")
            tot = unr + real
            days_p = sum(float(r["days_pnl_inr"]) for r in rows_subset if r["status"] == "OPEN")
            inv_all = sum(float(r["invested_inr"]) for r in rows_subset)
            cur_all = sum(float(r["current_inr"]) for r in rows_subset)
            cap_all = sum(_compute_position_capital(r) for r in rows_subset)
            cap_open = sum(_compute_position_capital(r) for r in rows_subset if r["status"] == "OPEN")
            pct = round(tot / cap_all * 100.0, 2) if cap_all > 0 else 0.0
            open_pct = round(unr / cap_open * 100.0, 2) if cap_open > 0 else 0.0
            days_pct = round(days_p / cap_open * 100.0, 2) if cap_open > 0 else 0.0
            winners = sum(1 for r in rows_subset if float(r["pnl_inr"]) > 0)
            losers = sum(1 for r in rows_subset if float(r["pnl_inr"]) < 0)
            n_tot = len(rows_subset)
            hit_rate = round(winners / n_tot * 100.0, 2) if n_tot > 0 else 0.0
            return {
                "count": n_tot,
                "open_count": sum(1 for r in rows_subset if r["status"] == "OPEN"),
                "closed_count": sum(1 for r in rows_subset if r["status"] != "OPEN"),
                "winners": winners,
                "losers": losers,
                "hit_rate_pct": hit_rate,
                "invested_inr": round(inv_all, 2),
                "current_inr": round(cur_all, 2),
                "unrealized_inr": round(unr, 2),
                "realized_inr": round(real, 2),
                "days_pnl_inr": round(days_p, 2),
                "days_pnl_pct": days_pct,
                "total_pnl_inr": round(tot, 2),
                "total_pnl_pct": pct,
                "open_pnl_pct": open_pct,
                "deployed_capital": round(cap_all, 2),
            }

        seg_summary = {
            "TOTAL": _seg_stats(all_rows),
            "EQUITY": _seg_stats([r for r in all_rows if r["segment"] == "EQUITY"]),
            "FUTURE": _seg_stats([r for r in all_rows if r["segment"] == "FUTURE"]),
            "OPTION": _seg_stats([r for r in all_rows if r["segment"] == "OPTION"]),
            "INTRADAY": _seg_stats([r for r in all_rows if r["product"] == "INTRADAY"]),
            "CARRY": _seg_stats([r for r in all_rows if r["product"] == "CARRY"]),
        }

        # Step 4: Persist Live P&L Snapshot to SQLite (throttled every 30s unless forced)
        if record_snapshot and all_rows:
            last_snap = conn.execute(
                "SELECT recorded_at FROM paper_pnl_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
            should_write = force_snapshot or last_snap is None
            if not should_write and last_snap is not None:
                try:
                    prev_dt = datetime.fromisoformat(last_snap["recorded_at"]).astimezone(IST)
                    if abs((now_ist - prev_dt).total_seconds()) >= _SNAPSHOT_MIN_INTERVAL_SEC:
                        should_write = True
                except ValueError:
                    should_write = True
            if should_write:
                tot = seg_summary["TOTAL"]
                eq = seg_summary["EQUITY"]
                fu = seg_summary["FUTURE"]
                op = seg_summary["OPTION"]
                conn.execute(
                    """
                    INSERT INTO paper_pnl_snapshots (
                        recorded_at, open_count,
                        equity_pnl_inr, equity_pnl_pct,
                        future_pnl_inr, future_pnl_pct,
                        option_pnl_inr, option_pnl_pct,
                        total_unrealized_inr, total_realized_inr,
                        total_pnl_inr, total_pnl_pct, deployed_capital, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso, tot["open_count"],
                        eq["total_pnl_inr"], eq["total_pnl_pct"],
                        fu["total_pnl_inr"], fu["total_pnl_pct"],
                        op["total_pnl_inr"], op["total_pnl_pct"],
                        tot["unrealized_inr"], tot["realized_inr"],
                        tot["total_pnl_inr"], tot["total_pnl_pct"],
                        tot["deployed_capital"], quote_source,
                    ),
                )

        conn.commit()

        # Recent Live P&L Snapshots for UI chart
        snap_rows = [
            dict(s)
            for s in conn.execute(
                "SELECT * FROM paper_pnl_snapshots ORDER BY id DESC LIMIT 120"
            ).fetchall()
        ]
        snap_rows.reverse()

    filtered = [r for r in all_rows if seg_f == "ALL" or r["segment"] == seg_f]
    return {
        "status": "ok",
        "paper_only": True,
        "quote_source": quote_source,
        "updated_at_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "segment_filter": seg_f,
        "settings": settings,
        "auto_events": auto_events,
        "summary": seg_summary,
        "positions": filtered,
        "pnl_history": [
            {
                "time_ist": datetime.fromisoformat(s["recorded_at"]).astimezone(IST).strftime("%m-%d %H:%M"),
                "total_pnl_inr": s["total_pnl_inr"],
                "total_pnl_pct": s["total_pnl_pct"],
                "equity_pnl_inr": s["equity_pnl_inr"],
                "future_pnl_inr": s["future_pnl_inr"],
                "option_pnl_inr": s["option_pnl_inr"],
                "open_count": s["open_count"],
            }
            for s in snap_rows
        ],
    }


def export_positions_csv(segment: str = "ALL", db_path: Path | str | None = None) -> str:
    seg = str(segment or "ALL").upper().strip()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id", "status", "segment", "underlying", "contract_symbol", "side", "product",
            "lots", "lot_size", "qty", "strike", "option_type", "expiry_date",
            "entry_price", "last_price", "close_price", "scrip_change_pct",
            "pnl_inr", "pnl_pct", "sl_price", "sl_pct", "target_price", "target_pct",
            "close_reason", "opened_at", "closed_at", "notes",
        ]
    )
    with _connect(db_path) as conn:
        if seg in SEGMENTS:
            rows = conn.execute(
                "SELECT * FROM paper_positions WHERE segment = ? ORDER BY id DESC", (seg,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM paper_positions ORDER BY id DESC").fetchall()
        for r in rows:
            writer.writerow(
                [
                    r["id"], r["status"], r["segment"], r["underlying"], r["contract_symbol"],
                    r["side"], r["product"], r["lots"], r["lot_size"], r["qty"],
                    r["strike"] if r["strike"] is not None else "",
                    r["option_type"], r["expiry_date"], r["entry_price"], r["last_price"],
                    r["close_price"] if r["close_price"] is not None else "",
                    r["scrip_change_pct"], r["pnl_inr"], r["pnl_pct"],
                    r["sl_price"] if r["sl_price"] is not None else "",
                    r["sl_pct"] if r["sl_pct"] is not None else "",
                    r["target_price"] if r["target_price"] is not None else "",
                    r["target_pct"] if r["target_pct"] is not None else "",
                    r["close_reason"], r["opened_at"], r["closed_at"] or "", r["notes"],
                ]
            )
    return buf.getvalue()


def export_pnl_snapshots_csv(limit: int = 5000, db_path: Path | str | None = None) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id", "recorded_at", "open_count",
            "equity_pnl_inr", "equity_pnl_pct",
            "future_pnl_inr", "future_pnl_pct",
            "option_pnl_inr", "option_pnl_pct",
            "total_unrealized_inr", "total_realized_inr",
            "total_pnl_inr", "total_pnl_pct", "deployed_capital", "source",
        ]
    )
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM paper_pnl_snapshots ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()
        for r in rows:
            writer.writerow(
                [
                    r["id"], r["recorded_at"], r["open_count"],
                    r["equity_pnl_inr"], r["equity_pnl_pct"],
                    r["future_pnl_inr"], r["future_pnl_pct"],
                    r["option_pnl_inr"], r["option_pnl_pct"],
                    r["total_unrealized_inr"], r["total_realized_inr"],
                    r["total_pnl_inr"], r["total_pnl_pct"],
                    r["deployed_capital"], r["source"],
                ]
            )
    return buf.getvalue()
