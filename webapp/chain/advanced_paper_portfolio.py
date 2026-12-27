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
from datetime import date, datetime, time as dt_time, timedelta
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
_LIVE_OC_LOCK = threading.Lock()
_LIVE_OC_CACHE: dict[str, tuple[float, dict]] = {}
_LIVE_OC_TTL_SEC = 60.0
_LIVE_IV_HISTORY: dict[str, list[tuple[float, float]]] = {}  # sym -> [(epoch_sec, atm_iv_pct), ...]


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

        CREATE TABLE IF NOT EXISTS paper_auto_sd1_bot (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            enabled INTEGER NOT NULL DEFAULT 0,
            symbol TEXT NOT NULL DEFAULT 'BANKNIFTY',
            lots INTEGER NOT NULL DEFAULT 1,
            target_delta REAL NOT NULL DEFAULT 0.50,
            sl_pct REAL NOT NULL DEFAULT 25.0,
            target_pct REAL NOT NULL DEFAULT 40.0,
            max_iv_pct REAL NOT NULL DEFAULT 18.0,
            use_kama_exit INTEGER NOT NULL DEFAULT 0,
            entry_start TEXT NOT NULL DEFAULT '11:00',
            entry_cutoff TEXT NOT NULL DEFAULT '14:45',
            exit_time TEXT NOT NULL DEFAULT '15:25',
            strategy_code TEXT NOT NULL DEFAULT 'no1_rising_iv_atm',
            strategy_name TEXT NOT NULL DEFAULT 'No.1 Steady Afternoon Rising-IV ATM Buy (11:00 · Δ0.50 · IV≤18% · SL25/TG40)',
            entry_filter TEXT NOT NULL DEFAULT 'iv_rising_buy',
            min_adx REAL NOT NULL DEFAULT 20.0,
            min_iv_rise REAL NOT NULL DEFAULT 0.40,
            max_trade_capital_inr REAL NOT NULL DEFAULT 50000.0,
            last_trade_date TEXT NOT NULL DEFAULT '',
            active_position_id INTEGER,
            last_event_key TEXT NOT NULL DEFAULT '',
            last_event_type TEXT NOT NULL DEFAULT '',
            last_event_summary TEXT NOT NULL DEFAULT '',
            last_event_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_bot_playbook (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            rank_slot INTEGER NOT NULL DEFAULT 0,
            description TEXT NOT NULL DEFAULT '',
            when_to_use TEXT NOT NULL DEFAULT '',
            backtest_summary TEXT NOT NULL DEFAULT '',
            symbol TEXT NOT NULL DEFAULT 'BANKNIFTY',
            mode TEXT NOT NULL DEFAULT 'intraday',
            option_strategy TEXT NOT NULL DEFAULT 'auto_directional_buy',
            entry_filter TEXT NOT NULL DEFAULT 'iv_rising_buy',
            entry_start TEXT NOT NULL DEFAULT '11:00',
            entry_cutoff TEXT NOT NULL DEFAULT '14:45',
            exit_time TEXT NOT NULL DEFAULT '15:25',
            target_delta REAL NOT NULL DEFAULT 0.50,
            sl_pct REAL NOT NULL DEFAULT 25.0,
            target_pct REAL NOT NULL DEFAULT 40.0,
            max_iv_pct REAL NOT NULL DEFAULT 18.0,
            min_adx REAL NOT NULL DEFAULT 20.0,
            min_iv_rise REAL NOT NULL DEFAULT 0.40,
            use_kama_exit INTEGER NOT NULL DEFAULT 0,
            est_cagr_pct REAL,
            max_dd_pct REAL,
            win_rate_pct REAL,
            profit_factor REAL,
            is_builtin INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_capital_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_date TEXT NOT NULL,
            tx_type TEXT NOT NULL,
            amount_inr REAL NOT NULL,
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_paper_cap_date
            ON paper_capital_ledger(tx_date, id);
        """
    )
    # Safe forward migration for existing SQLite DBs created before Playbook columns
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(paper_auto_sd1_bot)").fetchall()}
    migrations = [
        ("strategy_code", "TEXT NOT NULL DEFAULT 'no1_rising_iv_atm'"),
        ("strategy_name", "TEXT NOT NULL DEFAULT 'No.1 Steady Afternoon Rising-IV ATM Buy (11:00 · Δ0.50 · IV≤18% · SL25/TG40)'"),
        ("entry_filter", "TEXT NOT NULL DEFAULT 'iv_rising_buy'"),
        ("min_adx", "REAL NOT NULL DEFAULT 20.0"),
        ("min_iv_rise", "REAL NOT NULL DEFAULT 0.40"),
        ("max_trade_capital_inr", "REAL NOT NULL DEFAULT 50000.0"),
    ]
    for col_name, col_def in migrations:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE paper_auto_sd1_bot ADD COLUMN {col_name} {col_def}")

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
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_auto_sd1_bot
            (id, enabled, symbol, lots, target_delta, sl_pct, target_pct, max_iv_pct,
             use_kama_exit, entry_start, entry_cutoff, exit_time, strategy_code,
             strategy_name, entry_filter, min_adx, min_iv_rise, last_trade_date,
             active_position_id, last_event_key, last_event_type, last_event_summary,
             last_event_at, updated_at)
        VALUES (1, 0, 'BANKNIFTY', 1, 0.50, 25.0, 40.0, 18.0, 0, '11:00', '14:45', '15:25',
                'no1_rising_iv_atm',
                'No.1 Steady Afternoon Rising-IV ATM Buy (11:00 · Δ0.50 · IV≤18% · SL25/TG40)',
                'iv_rising_buy', 20.0, 0.40, '', NULL, '', '', '', '', ?)
        """,
        (now_iso,),
    )
    # Seed Built-in Top Verified Strategies so the user NEVER forgets what each combination does!
    builtin_playbook = [
        (
            "no1_rising_iv_atm",
            "No.1 Steady Afternoon Rising-IV ATM Buy (11:00 · Δ0.50 · IV≤18% · SL25/TG40)",
            1,
            "Low-Drawdown Steady Growth Strategy. Skips chaotic 09:15–10:59 open whipsaws. After 11:00 IST, waits for cheap ATM IV (≤18%) that is actively RISING (+0.40% over 30m) + confirmed trend (ADX≥20 + Supertrend), then buys ATM (Δ=0.50) CE or PE with tight SL -25% and quick Target +40% (exit 15:25).",
            "Best all-weather steady intraday option buying when market IV is calm/normal (≤18%) and afternoon trend + volatility expand.",
            "6m Backtest (0.35% cost): Net +25.27% (+₹50,531) · Est. ~57% CAGR · OOS +17.89% · Max DD ONLY -6.11% · WR 58.5% (41 trades) · PF 1.85",
            "BANKNIFTY", "intraday", "auto_directional_buy", "iv_rising_buy",
            "11:00", "14:45", "15:25", 0.50, 25.0, 40.0, 18.0, 20.0, 0.40, 0,
            56.9, 6.11, 58.5, 1.85, 1, now_iso,
        ),
        (
            "no2_sd1_breakout_kama",
            "No.2 Intraday ±1σ SD Breakout + KAMA Exit (09:20 · Δ0.65 · SL20/TG95)",
            2,
            "High-Asymmetry Trend Breakout Strategy. Uses Dhan's 20-session daily ±1σ band anchored to Prev Close. Stays flat inside ±1σ chop. If BANKNIFTY breaks ABOVE +1σ buys 0.65Δ CE; BELOW −1σ buys 0.65Δ PE. Cuts fakeouts fast with 5m KAMA Exit while riding huge trend days up to +95% Target.",
            "Best on strong directional breakout days (BANKNIFTY breaches ±1σ intraday on 61% of sessions). Keep strictly on BANKNIFTY index options.",
            "6m Backtest (Fyers ₹20+2pt): Net +27.93% (+₹55,851) · Est. ~63% CAGR · OOS +22.30% · Max DD -11.37% · WR 42.9% (56 trades) · PF 1.78",
            "BANKNIFTY", "intraday", "auto_directional_buy", "sd1_breakout",
            "09:20", "14:15", "15:25", 0.65, 20.0, 95.0, 24.0, 20.0, 0.40, 1,
            63.7, 11.37, 42.9, 1.78, 1, now_iso,
        ),
    ]
    for rec in builtin_playbook:
        conn.execute(
            """
            INSERT OR IGNORE INTO paper_bot_playbook (
                code, name, rank_slot, description, when_to_use, backtest_summary,
                symbol, mode, option_strategy, entry_filter, entry_start, entry_cutoff, exit_time,
                target_delta, sl_pct, target_pct, max_iv_pct, min_adx, min_iv_rise, use_kama_exit,
                est_cagr_pct, max_dd_pct, win_rate_pct, profit_factor, is_builtin, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rec,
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


def _check_live_bid_ask_spread(
    contract_symbol: str,
    fallback_ltp: float,
    *,
    max_spread_pct: float = 0.5,
    live_quote_override: dict | None = None,
) -> dict:
    """Check read-only live Bid/Ask spread and return Best-Ask Limit entry price.

    - Strictly read-only (Fyers quotes() / depth() ONLY; never places orders).
    - Spread % = (Ask - Bid) / ((Ask + Bid) / 2) * 100.
    - Blocks entry if Spread % > max_spread_pct (default 0.50%).
    - Returns `limit_entry_price = round(best_ask, 2)` for minimal-slippage Limit Buy.
    """
    ltp_fb = round(max(0.05, float(fallback_ltp or 0.0)), 2)
    max_sp = max(0.05, float(max_spread_pct or 0.5))
    cs = str(contract_symbol or "").strip().upper()

    bid = 0.0
    ask = 0.0
    ltp = ltp_fb
    source = "LTP_FALLBACK"

    if isinstance(live_quote_override, dict):
        bid = float(live_quote_override.get("bid") or 0.0)
        ask = float(live_quote_override.get("ask") or 0.0)
        ltp = float(live_quote_override.get("lp") or live_quote_override.get("ltp") or ltp_fb)
        source = str(live_quote_override.get("source") or "LIVE_OVERRIDE")
    elif cs:
        try:
            load_dotenv(FYERS_PROJECT_ROOT / ".env", override=False)
            client_id = os.getenv("FYERS_APP_ID") or os.getenv("FYERS_CLIENT_ID")
            access_file = FYERS_PROJECT_ROOT / "access.txt"
            token = access_file.read_text(encoding="utf-8").strip() if access_file.exists() else ""
            if client_id and token:
                fyers = fyersModel.FyersModel(client_id=client_id, token=token, log_path=None)
                _wait_for_fyers_request_slot()
                q_resp = fyers.quotes({"symbols": cs})
                if isinstance(q_resp, dict) and q_resp.get("s") == "ok" and q_resp.get("d"):
                    v = (q_resp["d"][0] or {}).get("v") or {}
                    lp_v = float(v.get("lp") or 0.0)
                    if lp_v > 0:
                        ltp = lp_v
                    bid = float(v.get("bid") or 0.0)
                    ask = float(v.get("ask") or 0.0)
                    if bid > 0 and ask > 0:
                        source = "FYERS_QUOTES"
                # If quotes() didn't include distinct top-of-book bid/ask, inspect read-only market depth
                if (bid <= 0 or ask <= 0 or abs(ask - bid) < 1e-6):
                    _wait_for_fyers_request_slot()
                    d_resp = fyers.depth({"symbol": cs, "ohlcv_flag": "1"})
                    if isinstance(d_resp, dict) and d_resp.get("s") == "ok" and isinstance(d_resp.get("d"), dict):
                        d_node = d_resp["d"].get(cs) or next(iter(d_resp["d"].values()), {})
                        bids_arr = d_node.get("bids") or []
                        asks_arr = d_node.get("ask") or d_node.get("asks") or []
                        if bids_arr and float(bids_arr[0].get("price") or 0.0) > 0:
                            bid = float(bids_arr[0]["price"])
                        if asks_arr and float(asks_arr[0].get("price") or 0.0) > 0:
                            ask = float(asks_arr[0]["price"])
                        if float(d_node.get("ltp") or 0.0) > 0:
                            ltp = float(d_node["ltp"])
                        if bid > 0 and ask > 0:
                            source = "FYERS_DEPTH"
        except Exception:
            pass

    if bid > 0 and ask > 0 and ask >= bid:
        mid = (bid + ask) / 2.0
        spread_pts = round(ask - bid, 2)
        spread_pct = round((spread_pts / mid) * 100.0, 3) if mid > 0 else 0.0
        allowed = spread_pct <= max_sp
        return {
            "allowed": allowed,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "ltp": round(ltp, 2),
            "mid": round(mid, 2),
            "spread_pts": spread_pts,
            "spread_pct": spread_pct,
            "max_spread_pct": max_sp,
            "limit_entry_price": round(ask, 2),
            "source": source,
            "reason": (
                f"Bid ₹{bid:.2f} | Ask ₹{ask:.2f} | Spread {spread_pct:.2f}% <= {max_sp:g}% (Best-Ask Limit ₹{ask:.2f})"
                if allowed
                else f"WIDE BID/ASK SPREAD BLOCKED: Bid ₹{bid:.2f} | Ask ₹{ask:.2f} | Spread {spread_pct:.2f}% > {max_sp:g}% max limit"
            ),
        }

    # Market closed / live orderbook depth unavailable -> graceful fallback to LTP
    return {
        "allowed": True,
        "bid": round(ltp, 2),
        "ask": round(ltp, 2),
        "ltp": round(ltp, 2),
        "mid": round(ltp, 2),
        "spread_pts": 0.0,
        "spread_pct": 0.0,
        "max_spread_pct": max_sp,
        "limit_entry_price": round(ltp, 2),
        "source": "LTP_FALLBACK",
        "reason": f"Live depth unavailable — using LTP ₹{ltp:.2f}",
    }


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


def _validate_sl_target_prices(
    side: str,
    entry_price: float,
    sl_price: float | None,
    target_price: float | None,
) -> None:
    """Prevent accidental percentage values entered into absolute ₹ price fields."""
    sd = str(side).upper().strip()
    ep = float(entry_price)
    if ep <= 0:
        return
    if sd == "BUY":
        if target_price is not None and target_price <= ep:
            raise ValueError(
                f"For BUY @ ₹{ep:.2f}, Target Price ₹{target_price:.2f} must be ABOVE entry price "
                f"(did you mean Target % = {target_price:g}%?)."
            )
        if sl_price is not None and sl_price >= ep:
            raise ValueError(
                f"For BUY @ ₹{ep:.2f}, SL Price ₹{sl_price:.2f} must be BELOW entry price "
                f"(use SL % for percentage stop-loss)."
            )
    elif sd == "SELL":
        if target_price is not None and target_price >= ep:
            raise ValueError(
                f"For SELL @ ₹{ep:.2f}, Target Price ₹{target_price:.2f} must be BELOW entry price "
                f"(use Target % for percentage target)."
            )
        if sl_price is not None and sl_price <= ep:
            raise ValueError(
                f"For SELL @ ₹{ep:.2f}, SL Price ₹{sl_price:.2f} must be ABOVE entry price "
                f"(use SL % for percentage stop-loss)."
            )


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
    _validate_sl_target_prices(sd, ep, sl_px, tg_px)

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
        sl_px = float(sl_price) if sl_price not in (None, "") else None
        sl_p = abs(float(sl_pct)) if sl_pct not in (None, "") else None
        tg_px = float(target_price) if target_price not in (None, "") else None
        tg_p = abs(float(target_pct)) if target_pct not in (None, "") else None
        _validate_sl_target_prices(row["side"], float(row["entry_price"]), sl_px, tg_px)
        conn.execute(
            """
            UPDATE paper_positions
            SET sl_price = ?, sl_pct = ?, target_price = ?, target_pct = ?, updated_at = ?
            WHERE id = ?
            """,
            (sl_px, sl_p, tg_px, tg_p, now_iso, int(position_id)),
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
    capital_xirr = get_capital_xirr_summary(
        total_pnl_inr=float(seg_summary["TOTAL"]["total_pnl_inr"]),
        today_date=now_ist.date(),
        db_path=db_path,
    )
    return {
        "status": "ok",
        "paper_only": True,
        "quote_source": quote_source,
        "updated_at_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "segment_filter": seg_f,
        "settings": settings,
        "auto_events": auto_events,
        "summary": seg_summary,
        "capital_xirr": capital_xirr,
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


# ---------------------------------------------------------------------------
# Automated Paper-Portfolio Bot: BANKNIFTY ±1σ SD Breakout (0.65Δ + KAMA Exit)
# Strictly Paper Trading ONLY (SQLite) — Zero Live Broker Orders!
# ---------------------------------------------------------------------------


def get_auto_sd1_bot_config(db_path: Path | str | None = None) -> dict:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM paper_auto_sd1_bot WHERE id = 1").fetchone()
        d = dict(row)
        d["enabled"] = bool(d.get("enabled"))
        d["use_kama_exit"] = bool(d.get("use_kama_exit"))
        return d


def list_bot_playbook_strategies(db_path: Path | str | None = None) -> list[dict]:
    """List all saved Playbook strategies (No.1, No.2, No.3+ user-saved low-DD scenarios) with full descriptions."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM paper_bot_playbook ORDER BY CASE WHEN rank_slot > 0 THEN rank_slot ELSE 999 END, id ASC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["use_kama_exit"] = bool(d.get("use_kama_exit"))
            d["is_builtin"] = bool(d.get("is_builtin"))
            out.append(d)
        return out


def save_bot_playbook_strategy(
    *,
    name: str,
    description: str = "",
    when_to_use: str = "",
    backtest_summary: str = "",
    symbol: str = "BANKNIFTY",
    mode: str = "intraday",
    option_strategy: str = "auto_directional_buy",
    entry_filter: str = "iv_rising_buy",
    entry_start: str = "11:00",
    entry_cutoff: str = "14:45",
    exit_time: str = "15:25",
    target_delta: float = 0.50,
    sl_pct: float = 25.0,
    target_pct: float = 40.0,
    max_iv_pct: float = 18.0,
    min_adx: float = 20.0,
    min_iv_rise: float = 0.40,
    use_kama_exit: bool = False,
    est_cagr_pct: float | None = None,
    max_dd_pct: float | None = None,
    win_rate_pct: float | None = None,
    profit_factor: float | None = None,
    rank_slot: int = 0,
    activate: bool = False,
    db_path: Path | str | None = None,
) -> dict:
    """Save a verified backtest strategy into your persistent SQLite Playbook so you never forget why/how to run it."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Strategy name is required.")
    sym = str(symbol or "BANKNIFTY").upper().strip()
    if sym not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym}")
    now_iso = datetime.now(IST).isoformat()
    slug = "".join(ch if ch.isalnum() else "_" for ch in clean_name.lower())[:28].strip("_") or "custom"
    code = f"user_{slug}_{int(time.time() * 1000) % 100000}"

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO paper_bot_playbook (
                code, name, rank_slot, description, when_to_use, backtest_summary,
                symbol, mode, option_strategy, entry_filter, entry_start, entry_cutoff, exit_time,
                target_delta, sl_pct, target_pct, max_iv_pct, min_adx, min_iv_rise, use_kama_exit,
                est_cagr_pct, max_dd_pct, win_rate_pct, profit_factor, is_builtin, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                code, clean_name[:140], int(rank_slot or 0),
                str(description or "")[:600], str(when_to_use or "")[:300], str(backtest_summary or "")[:300],
                sym, str(mode or "intraday").lower(), str(option_strategy or "auto_directional_buy"),
                str(entry_filter or "iv_rising_buy"), str(entry_start or "11:00")[:5],
                str(entry_cutoff or "14:45")[:5], str(exit_time or "15:25")[:5],
                max(0.45, min(0.85, float(target_delta))),
                max(0.0, min(100.0, float(sl_pct))),
                max(0.0, min(300.0, float(target_pct))),
                max(10.0, min(60.0, float(max_iv_pct))),
                max(5.0, min(50.0, float(min_adx))),
                max(0.05, min(5.0, float(min_iv_rise))),
                1 if use_kama_exit else 0,
                float(est_cagr_pct) if est_cagr_pct is not None else None,
                float(max_dd_pct) if max_dd_pct is not None else None,
                float(win_rate_pct) if win_rate_pct is not None else None,
                float(profit_factor) if profit_factor is not None else None,
                now_iso,
            ),
        )
        sid = cur.lastrowid
        conn.commit()
        row = dict(conn.execute("SELECT * FROM paper_bot_playbook WHERE id = ?", (sid,)).fetchone())
        row["use_kama_exit"] = bool(row.get("use_kama_exit"))
        row["is_builtin"] = bool(row.get("is_builtin"))
    if activate:
        activate_bot_playbook_strategy(int(row["id"]), db_path=db_path)
    return row


def activate_bot_playbook_strategy(strategy_id: int | str, db_path: Path | str | None = None) -> dict:
    """Load a Playbook strategy's exact settings into the active Auto Paper Bot."""
    with _connect(db_path) as conn:
        if str(strategy_id).isdigit():
            row = conn.execute("SELECT * FROM paper_bot_playbook WHERE id = ?", (int(strategy_id),)).fetchone()
        else:
            row = conn.execute("SELECT * FROM paper_bot_playbook WHERE code = ?", (str(strategy_id),)).fetchone()
        if not row:
            raise ValueError(f"Playbook strategy '{strategy_id}' not found.")
        s = dict(row)
    return update_auto_sd1_bot_config(
        symbol=s["symbol"],
        strategy_code=s["code"],
        strategy_name=s["name"],
        entry_filter=s["entry_filter"],
        entry_start=s["entry_start"],
        entry_cutoff=s["entry_cutoff"],
        exit_time=s["exit_time"],
        target_delta=s["target_delta"],
        sl_pct=s["sl_pct"],
        target_pct=s["target_pct"],
        max_iv_pct=s["max_iv_pct"],
        min_adx=s["min_adx"],
        min_iv_rise=s["min_iv_rise"],
        use_kama_exit=bool(s["use_kama_exit"]),
        db_path=db_path,
    )


def delete_bot_playbook_strategy(strategy_id: int, db_path: Path | str | None = None) -> bool:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM paper_bot_playbook WHERE id = ?", (int(strategy_id),)).fetchone()
        if not row:
            return False
        if row["is_builtin"]:
            raise ValueError("Built-in No.1 / No.2 reference strategies cannot be deleted.")
        conn.execute("DELETE FROM paper_bot_playbook WHERE id = ?", (int(strategy_id),))
        conn.commit()
        return True


def update_auto_sd1_bot_config(
    *,
    enabled: bool | None = None,
    symbol: str | None = None,
    lots: int | None = None,
    target_delta: float | None = None,
    sl_pct: float | None = None,
    target_pct: float | None = None,
    max_iv_pct: float | None = None,
    use_kama_exit: bool | None = None,
    entry_start: str | None = None,
    entry_cutoff: str | None = None,
    exit_time: str | None = None,
    strategy_code: str | None = None,
    strategy_name: str | None = None,
    entry_filter: str | None = None,
    min_adx: float | None = None,
    min_iv_rise: float | None = None,
    max_trade_capital_inr: float | None = None,
    reset_today_lock: bool = False,
    db_path: Path | str | None = None,
) -> dict:
    cur = get_auto_sd1_bot_config(db_path=db_path)
    sym = str(symbol or cur["symbol"]).upper().strip()
    if sym not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym}")
    # Enforce hard environment ceiling on AWS Cloud (e.g. ISOQUANT_STRICT_MAX_LOTS=1, ISOQUANT_MAX_CAPITAL_INR=50000)
    env_max_lots = int(os.environ.get("ISOQUANT_STRICT_MAX_LOTS", "25") or 25)
    env_max_cap = float(os.environ.get("ISOQUANT_MAX_CAPITAL_INR", "0") or 0.0)
    req_lots = max(1, min(env_max_lots, int(cur["lots"] if lots is None else lots)))
    req_cap = max(0.0, float(cur.get("max_trade_capital_inr", 50000.0) if max_trade_capital_inr is None else max_trade_capital_inr))
    if env_max_cap > 0:
        req_cap = min(req_cap, env_max_cap) if req_cap > 0 else env_max_cap
    now_iso = datetime.now(IST).isoformat()
    new_vals = (
        1 if (cur["enabled"] if enabled is None else bool(enabled)) else 0,
        sym,
        req_lots,
        max(0.45, min(0.85, float(cur["target_delta"] if target_delta is None else target_delta))),
        max(0.0, min(100.0, float(cur["sl_pct"] if sl_pct is None else sl_pct))),
        max(0.0, min(300.0, float(cur["target_pct"] if target_pct is None else target_pct))),
        max(10.0, min(60.0, float(cur["max_iv_pct"] if max_iv_pct is None else max_iv_pct))),
        1 if (cur["use_kama_exit"] if use_kama_exit is None else bool(use_kama_exit)) else 0,
        str(entry_start or cur["entry_start"]).strip()[:5],
        str(entry_cutoff or cur["entry_cutoff"]).strip()[:5],
        str(exit_time or cur["exit_time"]).strip()[:5],
        str(strategy_code or cur.get("strategy_code") or "no1_rising_iv_atm").strip()[:60],
        str(strategy_name or cur.get("strategy_name") or "No.1 Steady Afternoon Rising-IV ATM Buy").strip()[:160],
        str(entry_filter or cur.get("entry_filter") or "iv_rising_buy").strip()[:40],
        max(5.0, min(50.0, float(cur.get("min_adx", 20.0) if min_adx is None else min_adx))),
        max(0.05, min(5.0, float(cur.get("min_iv_rise", 0.40) if min_iv_rise is None else min_iv_rise))),
        req_cap,
        "" if reset_today_lock else cur["last_trade_date"],
        now_iso,
    )
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE paper_auto_sd1_bot
               SET enabled = ?, symbol = ?, lots = ?, target_delta = ?, sl_pct = ?,
                   target_pct = ?, max_iv_pct = ?, use_kama_exit = ?, entry_start = ?,
                   entry_cutoff = ?, exit_time = ?, strategy_code = ?, strategy_name = ?,
                   entry_filter = ?, min_adx = ?, min_iv_rise = ?, max_trade_capital_inr = ?,
                   last_trade_date = ?, updated_at = ?
             WHERE id = 1
            """,
            new_vals,
        )
        conn.commit()
    return get_auto_sd1_bot_config(db_path=db_path)


def _hhmm_to_mins(s: str, default_mins: int) -> int:
    try:
        hh, mm = str(s).strip().split(":")
        return int(hh) * 60 + int(mm)
    except Exception:
        return default_mins


def _safe_tg_cfg(db_path: Path | str | None = None) -> dict:
    try:
        from .telegram_notifier import get_telegram_config
        return get_telegram_config(db_path=db_path, mask_token=True)
    except Exception:
        return {"enabled": False, "has_token": False, "chat_id": "", "last_status": ""}


def prune_old_paper_snapshots(*, retain_days: int = 30, db_path: Path | str | None = None) -> int:
    """Prune `paper_pnl_snapshots` older than `retain_days` (for AWS Free Tier storage cap; keeps trades & XIRR forever!)."""
    days = max(7, int(retain_days))
    cutoff_iso = (datetime.now(IST) - timedelta(days=days)).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM paper_pnl_snapshots WHERE recorded_at < ?", (cutoff_iso,))
        deleted = cur.rowcount
        conn.commit()
        if deleted > 0:
            conn.execute("VACUUM")
        return deleted


def _get_readonly_fyers_model():
    """Return a read-only FyersModel instance (market data/quotes/history/optionchain ONLY)."""
    load_dotenv(FYERS_PROJECT_ROOT / ".env", override=False)
    client_id = os.getenv("FYERS_APP_ID") or os.getenv("FYERS_CLIENT_ID")
    access_file = FYERS_PROJECT_ROOT / "access.txt"
    token = access_file.read_text(encoding="utf-8").strip() if access_file.exists() else ""
    if not client_id or not token:
        return None
    return fyersModel.FyersModel(client_id=client_id, token=token, log_path=None)


def _solve_bs_iv_pct(
    spot: float,
    strike: float,
    t_years: float,
    price: float,
    option_type: str,
) -> float:
    """Fast Black-Scholes IV solver (%) via bisection when Fyers optionchain omits IV."""
    from .advanced_strategy_engine import bs_price_and_greeks

    if spot <= 0 or strike <= 0 or price <= 0.05 or t_years <= 0:
        return 0.0
    intrinsic = max(0.0, spot - strike) if option_type == "CE" else max(0.0, strike - spot)
    if price <= intrinsic + 0.05:
        return 0.0
    lo_iv, hi_iv = 0.01, 2.00
    for _ in range(30):
        mid = 0.5 * (lo_iv + hi_iv)
        val = bs_price_and_greeks(spot, strike, t_years, mid, option_type)["price"]
        if val < price:
            lo_iv = mid
        else:
            hi_iv = mid
    return round(0.5 * (lo_iv + hi_iv) * 100.0, 2)


def _fetch_live_option_chain_60s(symbol: str, *, in_market_hours: bool) -> tuple[dict | None, str]:
    """Read-only 60s cached live Fyers option chain for BANKNIFTY (zero 15-min delay during market hours!)."""
    if not in_market_hours:
        return None, "DB_SNAPSHOT"
    now_ep = time.time()
    with _LIVE_OC_LOCK:
        cached = _LIVE_OC_CACHE.get(symbol)
        if cached and (now_ep - cached[0]) < _LIVE_OC_TTL_SEC:
            return cached[1], "FYERS_LIVE_60S"
    try:
        from .advanced_strategy_engine import bs_price_and_greeks

        fyers = _get_readonly_fyers_model()
        if fyers is None:
            return None, "DB_SNAPSHOT"
        fyers_sym = "NSE:NIFTYBANK-INDEX" if symbol == "BANKNIFTY" else (SYMBOL_MAP.get(symbol) or f"NSE:{symbol}-EQ")
        _wait_for_fyers_request_slot()
        raw = fyers.optionchain({"symbol": fyers_sym, "strikecount": 10, "timestamp": ""})
        data = (raw or {}).get("data") or {}
        oc_list = data.get("optionsChain") or []
        if not oc_list:
            return None, "DB_SNAPSHOT"
        spot_v = 0.0
        by_k: dict[float, dict] = {}
        expiry_str = ""
        exps = data.get("expiryData") or []
        if exps and isinstance(exps[0], dict):
            # Convert DD-MM-YYYY -> YYYY-MM-DD if present
            raw_d = str(exps[0].get("date") or "")
            if len(raw_d) == 10 and raw_d[2] == "-":
                dd, mm, yy = raw_d.split("-")
                expiry_str = f"{yy}-{mm}-{dd}"
        dte_d = 7.0
        if expiry_str:
            try:
                exp_dt = datetime.fromisoformat(f"{expiry_str}T15:30:00").replace(tzinfo=IST)
                rem_days = (exp_dt - datetime.now(IST)).total_seconds() / 86400.0
                dte_d = round(max(rem_days, 1.0 / 24.0), 4)
            except Exception:
                pass
        t_years = max(dte_d / 365.0, 1.0 / (365.0 * 24.0))
        for item in oc_list:
            opt_t = str(item.get("option_type") or "").upper()
            k = float(item.get("strike_price") or 0.0)
            if opt_t not in ("CE", "PE") or k <= 0:
                if float(item.get("ltp") or 0.0) > 0 and spot_v <= 0:
                    spot_v = float(item["ltp"])
                continue
            ltp_v = float(item.get("ltp") or 0.0)
            iv_raw = float(item.get("iv") or item.get("implied_volatility") or 0.0)
            iv_pct = round(iv_raw * 100.0, 2) if 0 < iv_raw <= 3.0 else round(iv_raw, 2)
            row = by_k.setdefault(k, {"strike": k})
            row[opt_t] = {
                "option_symbol": str(item.get("symbol") or ""),
                "ltp": ltp_v,
                "bid": float(item.get("bid") or 0.0),
                "ask": float(item.get("ask") or 0.0),
                "iv_pct": iv_pct,
                "delta": item.get("delta"),
                "oi": int(item.get("oi") or 0),
            }
        rows = [by_k[k] for k in sorted(by_k.keys())]
        if not rows:
            return None, "DB_SNAPSHOT"
        if spot_v <= 0:
            spot_v = rows[len(rows) // 2]["strike"]
        # Solve exact Black-Scholes IV & Delta whenever Fyers omits iv/delta
        for r in rows:
            k_v = float(r["strike"])
            for opt_t in ("CE", "PE"):
                leg = r.get(opt_t)
                if not leg:
                    continue
                if float(leg.get("iv_pct") or 0.0) <= 0.5 and float(leg.get("ltp") or 0.0) > 0.1:
                    leg["iv_pct"] = _solve_bs_iv_pct(spot_v, k_v, t_years, float(leg["ltp"]), opt_t)
                if leg.get("delta") is None and float(leg.get("iv_pct") or 0.0) > 0.5:
                    g = bs_price_and_greeks(spot_v, k_v, t_years, float(leg["iv_pct"]) / 100.0, opt_t)
                    leg["delta"] = round(float(g["delta"]), 3)
        atm_row = min(rows, key=lambda r: abs(r["strike"] - spot_v))
        iv_pair = [float((atm_row.get(t) or {}).get("iv_pct") or 0.0) for t in ("CE", "PE")]
        iv_pair = [v for v in iv_pair if v > 0.5]
        atm_iv = round(sum(iv_pair) / len(iv_pair), 2) if iv_pair else 0.0
        parsed = {
            "status": "ok",
            "symbol": symbol,
            "expiry": expiry_str,
            "spot": spot_v,
            "atm_strike": atm_row["strike"],
            "atm_iv_pct": atm_iv,
            "dte_days": dte_d,
            "rows": rows,
        }
        with _LIVE_OC_LOCK:
            _LIVE_OC_CACHE[symbol] = (now_ep, parsed)
        return parsed, "FYERS_LIVE_60S"
    except Exception:
        return None, "DB_SNAPSHOT"


def _compute_live_30m_iv_change(symbol: str, cur_atm_iv: float, now_ist: datetime) -> tuple[float, float]:
    """Track rolling 30-min ATM IV expansion combining live 60s memory ticks + today's DB snapshots."""
    now_ep = now_ist.timestamp()
    with _LIVE_OC_LOCK:
        hist = _LIVE_IV_HISTORY.setdefault(symbol, [])
        if cur_atm_iv > 0.5 and (not hist or (now_ep - hist[-1][0]) >= 45.0):
            hist.append((now_ep, cur_atm_iv))
        # Keep only last 90 minutes of live ticks
        cutoff_ep = now_ep - 5400.0
        hist[:] = [(t, v) for (t, v) in hist if t >= cutoff_ep]
        mem_pts = list(hist)

    # Prefer point ~25-40 minutes ago in live memory ticks; else fall back to today's OptionChainSnapshot DB
    target_ep = now_ep - 1800.0
    older = [v for (t, v) in mem_pts if t <= now_ep - 900.0]
    if older:
        ref_iv = min(mem_pts, key=lambda x: abs(x[0] - target_ep))[1]
        return round(cur_atm_iv - ref_iv, 2), round(ref_iv, 2)

    try:
        from .advanced_strategy_engine import get_intraday_iv_charts_payload
        ivp = get_intraday_iv_charts_payload(symbol, days=1)
        sig = (ivp or {}).get("alert_signal") or {}
        chg = float(sig.get("iv_chg_recent") or 0.0)
        return round(chg, 2), round(cur_atm_iv - chg, 2)
    except Exception:
        return 0.0, round(cur_atm_iv, 2)


def evaluate_auto_sd1_paper_bot(
    *,
    now_dt: datetime | None = None,
    db_path: Path | str | None = None,
    allow_actions: bool = True,
) -> dict:
    """Evaluate active Playbook strategy (No.1 Rising-IV ATM Buy, No.2 ±1σ SD Breakout + KAMA, or custom Top-3) in SQLite Paper Portfolio!"""
    import numpy as np
    from .advanced_strategy_engine import bs_price_and_greeks, get_option_chain_payload
    from .backtesting_engine import _calc_adx, _calc_kama, _calc_rsi, _calc_supertrend, _load_raw_bars_with_warmup
    from .option_backtesting_engine import compute_daily_sd_profile

    cfg = get_auto_sd1_bot_config(db_path=db_path)
    sym = cfg["symbol"]
    entry_filter = str(cfg.get("entry_filter") or "iv_rising_buy").strip()
    strat_code = str(cfg.get("strategy_code") or "no1_rising_iv_atm").strip()
    strat_name = str(cfg.get("strategy_name") or strat_code).strip()
    tag_prefix = f"[AUTO-BOT:{strat_code}]" if strat_code != "no2_sd1_breakout_kama" else "[AUTO-SD1-KAMA]"

    now_ist = (now_dt or datetime.now(IST)).astimezone(IST)
    today_str = now_ist.date().isoformat()
    now_mins = now_ist.hour * 60 + now_ist.minute
    is_weekday = now_ist.weekday() < 5
    entry_start_m = _hhmm_to_mins(cfg["entry_start"], 11 * 60)
    entry_cut_m = _hhmm_to_mins(cfg["entry_cutoff"], 14 * 60 + 45)
    exit_m = _hhmm_to_mins(cfg["exit_time"], 15 * 60 + 25)
    in_market_hours = is_weekday and (9 * 60 + 15 <= now_mins <= 15 * 60 + 30)

    # 1. Load live 5m futures/index bars -> Live Spot + KAMA(10,2,30) + Supertrend + RSI + ADX
    # On local PC reads PostgreSQL; on AWS Free Tier (no PostgreSQL) automatically falls back to live Fyers 5m Futures history!
    bars_5m = []
    bar_source = "POSTGRES_DB"
    try:
        bars_5m, _ = _load_raw_bars_with_warmup(sym, "5m", "1w")
    except Exception:
        bars_5m = []
    if not bars_5m:
        bar_source = "FYERS_LIVE_5M"
        try:
            fyers = _get_readonly_fyers_model()
            if fyers is not None:
                # Derive exact active monthly futures contract (e.g. NSE:BANKNIFTY26DECFUT) so RSI/ADX/ST match Local PC backtests!
                cand_syms = []
                if sym == "BANKNIFTY":
                    try:
                        live_oc_probe, _ = _fetch_live_option_chain_60s(sym, in_market_hours=True)
                        exp_iso = str((live_oc_probe or {}).get("expiry") or "")
                        if len(exp_iso) == 10:
                            exp_d = date.fromisoformat(exp_iso)
                            cand_syms.append(f"NSE:BANKNIFTY{exp_d.strftime('%y%b').upper()}FUT")
                    except Exception:
                        pass
                    # Fallback active/next month futures + Index
                    cand_syms.append(f"NSE:BANKNIFTY{now_ist.strftime('%y%b').upper()}FUT")
                    cand_syms.append("NSE:NIFTYBANK-INDEX")
                else:
                    cand_syms.append(SYMBOL_MAP.get(sym) or f"NSE:{sym}-EQ")

                seen_c = set()
                for f_sym in cand_syms:
                    if f_sym in seen_c:
                        continue
                    seen_c.add(f_sym)
                    _wait_for_fyers_request_slot()
                    raw_h = fyers.history({
                        "symbol": f_sym,
                        "resolution": "5",
                        "date_format": "1",
                        "range_from": (now_ist.date() - timedelta(days=14)).isoformat(),
                        "range_to": now_ist.date().isoformat(),
                        "cont_flag": "1",
                    })
                    candles = (raw_h or {}).get("candles") or []
                    if len(candles) >= 25:
                        bar_source = f"FYERS_LIVE_5M:{f_sym}"
                        for row in candles:
                            bars_5m.append({
                                "timestamp": datetime.fromtimestamp(float(row[0]), tz=IST),
                                "open": float(row[1]), "high": float(row[2]),
                                "low": float(row[3]), "close": float(row[4]),
                                "volume": float(row[5]),
                            })
                        break
        except Exception:
            bars_5m = []
    kama_val = None
    live_spot = None
    st_dir_val = 0
    rsi_val = 50.0
    adx_val = 20.0
    if bars_5m:
        hi = np.array([float(b["high"]) for b in bars_5m], dtype=np.float64)
        lo = np.array([float(b["low"]) for b in bars_5m], dtype=np.float64)
        cl = np.array([float(b["close"]) for b in bars_5m], dtype=np.float64)
        live_spot = float(cl[-1])
        if len(cl) >= 12:
            ka = _calc_kama(cl, 10, 2, 30)
            if not np.isnan(ka[-1]):
                kama_val = round(float(ka[-1]), 2)
        if len(cl) >= 16:
            st_d, _ = _calc_supertrend(hi, lo, cl, 10, 3.0)
            st_dir_val = int(st_d[-1])
            rv = _calc_rsi(cl, 14)
            if not np.isnan(rv[-1]):
                rsi_val = round(float(rv[-1]), 1)
            av, _, _ = _calc_adx(hi, lo, cl, 14)
            if not np.isnan(av[-1]):
                adx_val = round(float(av[-1]), 1)

    # Try read-only live Fyers futures quote if available so spot stays tick-fresh
    try:
        fut_sym, _, _ = resolve_contract_symbol("FUTURE", sym)
        qmap, _ = fetch_live_quotes_readonly([(fut_sym, "FUTURE", sym)])
        if fut_sym in qmap and float(qmap[fut_sym].get("lp") or 0.0) > 0:
            live_spot = float(qmap[fut_sym]["lp"])
    except Exception:
        pass

    # 2. Load Option Chain (True Live 60s Fyers Chain during market hours, DB fallback offline!)
    chain = {}
    iv_data_source = "DB_SNAPSHOT"
    atm_iv_pct = 16.0
    target_ce = None
    target_pe = None
    try:
        live_oc, iv_data_source = _fetch_live_option_chain_60s(sym, in_market_hours=in_market_hours)
        chain = live_oc if (live_oc and live_oc.get("status") == "ok") else get_option_chain_payload(sym)
        if chain.get("status") == "ok":
            if live_spot is None and chain.get("spot"):
                live_spot = float(chain["spot"])
            if float(chain.get("atm_iv_pct") or 0.0) > 0.5:
                atm_iv_pct = float(chain["atm_iv_pct"])
            dte_d = max(1, int(chain.get("dte_days") or 7))
            t_yrs = max(1 / 365.0, dte_d / 365.0)
            td = float(cfg["target_delta"])
            sp_ref = float(live_spot or chain.get("spot") or 0.0)

            def _pick(opt_t: str):
                cands = []
                for r in chain.get("rows") or []:
                    side = r.get(opt_t)
                    if not side:
                        continue
                    k = float(r["strike"])
                    iv_p = float(side.get("iv_pct") or atm_iv_pct)
                    g = bs_price_and_greeks(sp_ref, k, t_yrs, max(0.08, iv_p / 100.0), opt_t) if sp_ref > 0 else {"delta": 0.5, "price": 0.0}
                    raw_d = side.get("delta")
                    dv = float(raw_d) if (raw_d is not None and abs(float(raw_d)) > 1e-4) else float(g["delta"])
                    ltp_v = float(side.get("ltp") or g["price"])
                    if ltp_v <= 0.5:
                        continue
                    cands.append({
                        "strike": k,
                        "option_type": opt_t,
                        "contract_symbol": side.get("option_symbol") or f"NSE:{sym}{int(k)}{opt_t}",
                        "expiry_date": chain.get("expiry") or "",
                        "ltp": round(ltp_v, 2),
                        "delta": round(dv, 3),
                        "iv_pct": round(iv_p, 2),
                    })
                return min(cands, key=lambda c: abs(abs(c["delta"]) - td)) if cands else None

            target_ce = _pick("CE")
            target_pe = _pick("PE")
    except Exception:
        pass

    live_iv_chg_30m, ref_iv_30m = _compute_live_30m_iv_change(sym, atm_iv_pct, now_ist)

    # 3. Compute Today's Dhan 20-Session ±1σ Breakout Levels (safe fallback if PostgreSQL not present on AWS)
    sd_prof = {}
    try:
        sd_prof = compute_daily_sd_profile(sym, live_ltp=live_spot, atm_iv_pct=atm_iv_pct)
    except Exception:
        sd_prof = {}
    sd1_hi = sd_prof.get("sd1_high")
    sd1_lo = sd_prof.get("sd1_low")
    sd1_pts = sd_prof.get("sd1_pts")
    sd_pct = sd_prof.get("sd_20d_pct")

    # 4. Check Active Paper Position owned by this Auto Bot
    active_pos = None
    with _connect(db_path) as conn:
        if cfg.get("active_position_id"):
            r = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (cfg["active_position_id"],)).fetchone()
            if r and r["status"] == "OPEN":
                active_pos = dict(r)
            elif r and r["status"] == "CLOSED":
                conn.execute("UPDATE paper_auto_sd1_bot SET active_position_id = NULL, updated_at = ? WHERE id = 1", (now_ist.isoformat(),))
                conn.commit()
                cfg["active_position_id"] = None

    event = None
    bot_status = "PAUSED" if not cfg["enabled"] else "WATCHING"
    status_detail = f"Auto Paper Bot is paused on [{strat_name}]. Click Enable Auto Paper Bot to run live paper simulation + 3-min beep alerts."

    if active_pos:
        bot_status = f"OPEN LONG {int(active_pos['strike'] or 0)} {active_pos['option_type']}"
        live_opt_ltp = float(active_pos["last_price"] or active_pos["entry_price"])
        try:
            qmap, _ = fetch_live_quotes_readonly([(active_pos["contract_symbol"], "OPTION", sym)])
            if active_pos["contract_symbol"] in qmap and float(qmap[active_pos["contract_symbol"]].get("lp") or 0.0) > 0:
                live_opt_ltp = float(qmap[active_pos["contract_symbol"]]["lp"])
        except Exception:
            pass

        entry_p = float(active_pos["entry_price"])
        pnl_pct = ((live_opt_ltp - entry_p) / entry_p * 100.0) if entry_p > 0 else 0.0
        pnl_inr = (live_opt_ltp - entry_p) * int(active_pos["qty"])
        opt_t = str(active_pos["option_type"]).upper()
        kama_txt = f" · KAMA ₹{kama_val or '—'}" if cfg["use_kama_exit"] else ""
        status_detail = (
            f"[{strat_name}] Holding {active_pos['contract_symbol']} @ ₹{entry_p:.1f} → LTP ₹{live_opt_ltp:.1f} "
            f"({pnl_pct:+.1f}%, ₹{pnl_inr:+,.0f}) · SL -{cfg['sl_pct']:g}% / TG +{cfg['target_pct']:g}%{kama_txt} / Exit {cfg['exit_time']}."
        )

        # Evaluate ALL 4 Auto-Exit Conditions (when enabled & allow_actions)
        exit_code = None
        exit_reason = None
        if allow_actions and cfg["enabled"]:
            if cfg["sl_pct"] > 0 and pnl_pct <= -abs(cfg["sl_pct"]):
                exit_code = "AUTO_EXIT_SL"
                exit_reason = f"{tag_prefix} Stop-Loss Hit ({pnl_pct:.1f}% ≤ -{cfg['sl_pct']:g}%)"
            elif cfg["target_pct"] > 0 and pnl_pct >= abs(cfg["target_pct"]):
                exit_code = "AUTO_EXIT_TARGET"
                exit_reason = f"{tag_prefix} Target Hit (+{pnl_pct:.1f}% ≥ +{cfg['target_pct']:g}%)"
            elif cfg["use_kama_exit"] and kama_val is not None and live_spot is not None:
                if opt_t == "CE" and live_spot < kama_val:
                    exit_code = "AUTO_EXIT_KAMA"
                    exit_reason = f"{tag_prefix} KAMA Exit (Spot ₹{live_spot:.0f} < KAMA ₹{kama_val:.0f})"
                elif opt_t == "PE" and live_spot > kama_val:
                    exit_code = "AUTO_EXIT_KAMA"
                    exit_reason = f"{tag_prefix} KAMA Exit (Spot ₹{live_spot:.0f} > KAMA ₹{kama_val:.0f})"
            elif is_weekday and now_mins >= exit_m:
                exit_code = "AUTO_EXIT_TIME"
                exit_reason = f"{tag_prefix} Intraday Time Square-Off ({cfg['exit_time']} IST)"

            if exit_code and exit_reason:
                closed = close_paper_position(
                    int(active_pos["id"]),
                    close_price=live_opt_ltp,
                    close_reason=exit_reason,
                    now_dt=now_ist,
                    db_path=db_path,
                )
                ev_key = f"{exit_code}:{active_pos['id']}:{today_str}"
                summary = f"AUTO CLOSED {int(active_pos['strike'] or 0)} {opt_t} @ ₹{live_opt_ltp:.1f} ({pnl_pct:+.1f}% / ₹{pnl_inr:+,.0f}) — {exit_reason}"
                with _connect(db_path) as conn:
                    conn.execute(
                        """
                        UPDATE paper_auto_sd1_bot
                           SET active_position_id = NULL, last_event_key = ?, last_event_type = ?,
                               last_event_summary = ?, last_event_at = ?, updated_at = ?
                         WHERE id = 1
                        """,
                        (ev_key, exit_code, summary, now_ist.isoformat(), now_ist.isoformat()),
                    )
                    conn.commit()
                active_pos = None
                bot_status = "DONE TODAY (EXITED)"
                status_detail = summary
                event = {
                    "event_key": ev_key,
                    "event_type": exit_code,
                    "title": f"🔔 AUTO PAPER EXIT: {sym} {int(closed['strike'] or 0)} {opt_t}",
                    "summary": summary,
                    "reason": exit_reason,
                    "contract_symbol": closed["contract_symbol"],
                    "strike": closed["strike"],
                    "option_type": opt_t,
                    "entry_price": round(entry_p, 2),
                    "exit_price": round(live_opt_ltp, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "pnl_inr": round(pnl_inr, 2),
                    "spot": round(live_spot, 2) if live_spot else None,
                    "kama": kama_val,
                }
                try:
                    from .telegram_notifier import send_telegram_alert
                    send_telegram_alert(
                        event["title"],
                        f"Strategy: {strat_name}\nContract: {closed['contract_symbol']}\n"
                        f"Entry ₹{entry_p:.1f} → Exit ₹{live_opt_ltp:.1f}\n"
                        f"Paper P&L: {pnl_pct:+.2f}% (₹{pnl_inr:+,.0f})\nReason: {exit_reason}",
                        db_path=db_path,
                    )
                except Exception:
                    pass

    elif cfg["enabled"]:
        min_adx = float(cfg.get("min_adx") or 20.0)
        min_iv_rise = float(cfg.get("min_iv_rise") or 0.40)
        if cfg["last_trade_date"] == today_str:
            bot_status = "DONE TODAY (1/1 MAX)"
            status_detail = f"Completed today's [{strat_name}] paper trade ({today_str}). Resets automatically next trading day."
        elif not in_market_hours:
            bot_status = "ARMED (MARKET CLOSED)"
            status_detail = f"Armed [{strat_name}] for next session {cfg['entry_start']}–{cfg['entry_cutoff']} IST · Max IV ≤ {cfg['max_iv_pct']:g}% · SL -{cfg['sl_pct']:g}% / TG +{cfg['target_pct']:g}%."
        elif now_mins < entry_start_m or now_mins > entry_cut_m:
            bot_status = "ARMED (WAITING WINDOW)"
            status_detail = f"Waiting for {cfg['entry_start']}–{cfg['entry_cutoff']} IST entry window [{strat_name}]. Live Spot ₹{live_spot or '—'} · ATM IV {atm_iv_pct:.1f}% (Δ30m {live_iv_chg_30m:+.2f}%) · ADX {adx_val:.1f}."
        elif atm_iv_pct > float(cfg["max_iv_pct"]):
            bot_status = "SKIPPED (IV ABOVE CAP)"
            status_detail = f"ATM IV {atm_iv_pct:.1f}% > Max IV Cap {cfg['max_iv_pct']:g}% — protecting capital by skipping pricey options."
        else:
            chosen = None
            brk_dir = None
            brk_reason = None
            approaching_msg = None

            if entry_filter == "sd1_breakout" and live_spot is not None and sd1_hi is not None and sd1_lo is not None:
                if live_spot > float(sd1_hi) and target_ce:
                    chosen = target_ce
                    brk_dir = "BULLISH (+1σ BREAKOUT)"
                    brk_reason = f"{tag_prefix} +1σ Breakout (Spot ₹{live_spot:.0f} > +1σ ₹{sd1_hi:.0f}, Δ={target_ce['delta']:+.2f}, IV={atm_iv_pct:.1f}%)"
                elif live_spot < float(sd1_lo) and target_pe:
                    chosen = target_pe
                    brk_dir = "BEARISH (−1σ BREAKDOWN)"
                    brk_reason = f"{tag_prefix} −1σ Breakdown (Spot ₹{live_spot:.0f} < −1σ ₹{sd1_lo:.0f}, Δ={target_pe['delta']:+.2f}, IV={atm_iv_pct:.1f}%)"
                else:
                    dist_hi = ((float(sd1_hi) - live_spot) / live_spot * 100.0) if live_spot > 0 else 99.0
                    dist_lo = ((live_spot - float(sd1_lo)) / live_spot * 100.0) if live_spot > 0 else 99.0
                    if 0 <= dist_hi <= 0.15:
                        bot_status = "APPROACHING +1σ BREAKOUT"
                        approaching_msg = f"Spot ₹{live_spot:.0f} is only {dist_hi:.2f}% below +1σ ₹{sd1_hi:.0f}! Ready to auto-buy {int(target_ce['strike']) if target_ce else ''} CE."
                    elif 0 <= dist_lo <= 0.15:
                        bot_status = "APPROACHING −1σ BREAKDOWN"
                        approaching_msg = f"Spot ₹{live_spot:.0f} is only {dist_lo:.2f}% above −1σ ₹{sd1_lo:.0f}! Ready to auto-buy {int(target_pe['strike']) if target_pe else ''} PE."
                    else:
                        bot_status = "WATCHING INSIDE ±1σ"
                        status_detail = f"Spot ₹{live_spot:.0f} inside ±1σ [₹{sd1_lo:.0f} – ₹{sd1_hi:.0f}] · KAMA ₹{kama_val or '—'} · ATM IV {atm_iv_pct:.1f}%."

            elif entry_filter == "iv_rising_buy":
                iv_ok = live_iv_chg_30m >= min_iv_rise
                adx_ok = adx_val >= min_adx
                if iv_ok and adx_ok and st_dir_val == 1 and rsi_val >= 55.0 and target_ce:
                    chosen = target_ce
                    brk_dir = "BULLISH (RISING-IV + TREND)"
                    brk_reason = f"{tag_prefix} Rising-IV Bullish (IV {atm_iv_pct:.1f}%, ΔIV {live_iv_chg_30m:+.2f}%, ADX {adx_val:.1f}, ST UP, RSI {rsi_val:.0f}, Δ={target_ce['delta']:+.2f})"
                elif iv_ok and adx_ok and st_dir_val == -1 and rsi_val <= 45.0 and target_pe:
                    chosen = target_pe
                    brk_dir = "BEARISH (RISING-IV + TREND)"
                    brk_reason = f"{tag_prefix} Rising-IV Bearish (IV {atm_iv_pct:.1f}%, ΔIV {live_iv_chg_30m:+.2f}%, ADX {adx_val:.1f}, ST DN, RSI {rsi_val:.0f}, Δ={target_pe['delta']:+.2f})"
                elif adx_ok and st_dir_val != 0 and live_iv_chg_30m >= (min_iv_rise * 0.60):
                    side_lbl = "CE (BULLISH)" if st_dir_val == 1 else "PE (BEARISH)"
                    bot_status = f"APPROACHING RISING-IV {side_lbl}"
                    approaching_msg = f"Trend confirmed (ADX {adx_val:.1f}, ST {'UP' if st_dir_val==1 else 'DN'}) & IV rising {live_iv_chg_30m:+.2f}% (needs ≥ +{min_iv_rise:.2f}%) — ready to auto-buy ATM {side_lbl}!"
                else:
                    bot_status = "WATCHING RISING-IV + TREND"
                    status_detail = f"ATM IV {atm_iv_pct:.1f}% (≤{cfg['max_iv_pct']:g}% ✅) · ΔIV(30m) {live_iv_chg_30m:+.2f}% (need ≥+{min_iv_rise:.2f}%) · ADX {adx_val:.1f} (need ≥{min_adx:g}) · ST {'UP' if st_dir_val==1 else ('DN' if st_dir_val==-1 else 'FLAT')} · RSI {rsi_val:.0f}."

            else:
                # Generic support for saved custom strategies (tech_adx_trend, tech_pcr_greeks, sr_breakout, orb_breakout)
                adx_ok = adx_val >= min_adx
                if adx_ok and st_dir_val == 1 and rsi_val >= 54.0 and target_ce:
                    chosen = target_ce
                    brk_dir = f"BULLISH ({entry_filter.upper()})"
                    brk_reason = f"{tag_prefix} {entry_filter} Bullish (Spot ₹{live_spot or 0:.0f}, ADX {adx_val:.1f}, IV {atm_iv_pct:.1f}%, Δ={target_ce['delta']:+.2f})"
                elif adx_ok and st_dir_val == -1 and rsi_val <= 46.0 and target_pe:
                    chosen = target_pe
                    brk_dir = f"BEARISH ({entry_filter.upper()})"
                    brk_reason = f"{tag_prefix} {entry_filter} Bearish (Spot ₹{live_spot or 0:.0f}, ADX {adx_val:.1f}, IV {atm_iv_pct:.1f}%, Δ={target_pe['delta']:+.2f})"
                else:
                    bot_status = f"WATCHING ({entry_filter.upper()})"
                    status_detail = f"[{strat_name}] Waiting for signal · Spot ₹{live_spot or '—'} · ADX {adx_val:.1f} · RSI {rsi_val:.0f} · IV {atm_iv_pct:.1f}%."

            if approaching_msg:
                status_detail = approaching_msg

            if chosen and allow_actions:
                # 1) Live Bid–Ask Spread Guard (default max 0.50%) + Best-Ask Limit Entry Price
                max_spread_pct = float(os.environ.get("ISOQUANT_MAX_SPREAD_PCT", "0.5") or 0.5)
                spread_info = _check_live_bid_ask_spread(
                    chosen["contract_symbol"],
                    chosen["ltp"],
                    max_spread_pct=max_spread_pct,
                )
                if not spread_info["allowed"]:
                    bot_status = f"SKIPPED (SPREAD {spread_info['spread_pct']:.2f}% > {max_spread_pct:g}%)"
                    status_detail = (
                        f"Spread Guard Blocked {int(chosen['strike'])} {chosen['option_type']}: "
                        f"{spread_info['reason']}"
                    )
                    sp_key = f"SPREAD_BLOCK:{int(chosen['strike'])}{chosen['option_type']}:{today_str}:{now_ist.strftime('%H%M')}"
                    if cfg.get("last_event_key") != sp_key:
                        with _connect(db_path) as conn:
                            conn.execute(
                                "UPDATE paper_auto_sd1_bot SET last_event_key = ?, last_event_type = 'SPREAD_BLOCK', last_event_summary = ?, last_event_at = ?, updated_at = ? WHERE id = 1",
                                (sp_key, status_detail, now_ist.isoformat(), now_ist.isoformat()),
                            )
                            conn.commit()
                        try:
                            from .telegram_notifier import send_telegram_alert
                            send_telegram_alert(
                                "⚠️ TRADE SKIPPED — WIDE BID/ASK SPREAD",
                                f"Strategy: {strat_name}\n"
                                f"Contract: {chosen['contract_symbol']}\n"
                                f"Bid: ₹{spread_info['bid']:.2f} | Ask: ₹{spread_info['ask']:.2f} | Spread: {spread_info['spread_pct']:.2f}% (Max {max_spread_pct:g}%)\n"
                                f"Action: Skipped to protect against slippage.",
                                db_path=db_path,
                            )
                        except Exception:
                            pass
                    chosen = None
                else:
                    chosen["bid"] = spread_info["bid"]
                    chosen["ask"] = spread_info["ask"]
                    chosen["spread_pct"] = spread_info["spread_pct"]
                    chosen["spread_source"] = spread_info["source"]
                    # Always use Live Best Ask as the realistic Limit Buy entry price
                    chosen["entry_limit_price"] = spread_info["limit_entry_price"]

            if chosen and allow_actions:
                # 2) Hard Risk Guardrail: enforce strict max lots AND ₹50,000 max trade capital cap!
                env_max_lots = int(os.environ.get("ISOQUANT_STRICT_MAX_LOTS", "25") or 25)
                env_max_cap = float(os.environ.get("ISOQUANT_MAX_CAPITAL_INR", "0") or 0.0)
                eff_lots = max(1, min(int(cfg["lots"]), env_max_lots))
                max_cap_inr = float(cfg.get("max_trade_capital_inr", 50000.0) or 0.0)
                if env_max_cap > 0:
                    max_cap_inr = min(max_cap_inr, env_max_cap) if max_cap_inr > 0 else env_max_cap
                lot_sz_chk = get_lot_sizes().get(sym, 30 if sym == "BANKNIFTY" else 1)
                entry_px = float(chosen.get("entry_limit_price") or chosen["ltp"])
                est_trade_cost = round(entry_px * lot_sz_chk * eff_lots, 2)
                if max_cap_inr > 0 and est_trade_cost > max_cap_inr:
                    bot_status = f"BLOCKED (₹{est_trade_cost:,.0f} > ₹{max_cap_inr:,.0f} CAP)"
                    status_detail = (
                        f"Safety Guardrail Blocked {int(chosen['strike'])} {chosen['option_type']}: "
                        f"Best Ask ₹{entry_px:.2f} × {lot_sz_chk * eff_lots} qty = ₹{est_trade_cost:,.0f} "
                        f"exceeds your ₹{max_cap_inr:,.0f} Hard Capital Limit!"
                    )
                    blk_key = f"CAP_BLOCK:{int(chosen['strike'])}{chosen['option_type']}:{today_str}"
                    if cfg.get("last_event_key") != blk_key:
                        with _connect(db_path) as conn:
                            conn.execute(
                                "UPDATE paper_auto_sd1_bot SET last_event_key = ?, last_event_type = 'CAP_BLOCK', last_event_summary = ?, last_event_at = ?, updated_at = ? WHERE id = 1",
                                (blk_key, status_detail, now_ist.isoformat(), now_ist.isoformat()),
                            )
                            conn.commit()
                        try:
                            from .telegram_notifier import send_telegram_alert
                            send_telegram_alert("⚠️ TRADE BLOCKED BY ₹50k CAPITAL CAP", status_detail, db_path=db_path)
                        except Exception:
                            pass
                    chosen = None

            if chosen and allow_actions:
                entry_px = float(chosen.get("entry_limit_price") or chosen["ltp"])
                bid_px = float(chosen.get("bid") or entry_px)
                ask_px = float(chosen.get("ask") or entry_px)
                sp_pct = float(chosen.get("spread_pct") or 0.0)
                opened = add_paper_position(
                    segment="OPTION",
                    underlying=sym,
                    side="BUY",
                    lots=eff_lots,
                    contract_symbol=chosen["contract_symbol"],
                    product="INTRADAY",
                    strike=chosen["strike"],
                    option_type=chosen["option_type"],
                    expiry_date=chosen["expiry_date"],
                    entry_price=entry_px,
                    sl_pct=float(cfg["sl_pct"]) if float(cfg["sl_pct"]) > 0 else None,
                    target_pct=float(cfg["target_pct"]) if float(cfg["target_pct"]) > 0 else None,
                    notes=f"{brk_reason} | BestAsk=₹{ask_px:.2f} (Bid=₹{bid_px:.2f}, Spread={sp_pct:.2f}%)",
                    now_dt=now_ist,
                    db_path=db_path,
                )
                ev_key = f"AUTO_ENTRY:{opened['id']}:{today_str}"
                summary = f"AUTO BOUGHT {int(chosen['strike'])} {chosen['option_type']} ({eff_lots} lot @ Best Ask ₹{entry_px:.2f}, Spread {sp_pct:.2f}%, Δ {chosen['delta']:+.2f}) — {brk_dir}"
                with _connect(db_path) as conn:
                    conn.execute(
                        """
                        UPDATE paper_auto_sd1_bot
                           SET active_position_id = ?, last_trade_date = ?, last_event_key = ?,
                               last_event_type = 'AUTO_ENTRY', last_event_summary = ?,
                               last_event_at = ?, updated_at = ?
                         WHERE id = 1
                        """,
                        (opened["id"], today_str, ev_key, summary, now_ist.isoformat(), now_ist.isoformat()),
                    )
                    conn.commit()
                active_pos = opened
                bot_status = f"OPEN LONG {int(chosen['strike'])} {chosen['option_type']}"
                status_detail = summary
                event = {
                    "event_key": ev_key,
                    "event_type": "AUTO_ENTRY",
                    "title": f"🚀 AUTO PAPER ENTRY: BUY {sym} {int(chosen['strike'])} {chosen['option_type']}",
                    "summary": summary,
                    "reason": brk_reason,
                    "contract_symbol": chosen["contract_symbol"],
                    "strike": chosen["strike"],
                    "option_type": chosen["option_type"],
                    "entry_price": entry_px,
                    "best_bid": bid_px,
                    "best_ask": ask_px,
                    "spread_pct": sp_pct,
                    "delta": chosen["delta"],
                    "sl_pct": cfg["sl_pct"],
                    "target_pct": cfg["target_pct"],
                    "spot": round(live_spot, 2) if live_spot else None,
                    "kama": kama_val,
                }
                try:
                    from .telegram_notifier import send_telegram_alert
                    sl_ltp = round(entry_px * (1.0 - float(cfg["sl_pct"]) / 100.0), 1) if float(cfg["sl_pct"]) > 0 else "OFF"
                    tg_ltp = round(entry_px * (1.0 + float(cfg["target_pct"]) / 100.0), 1) if float(cfg["target_pct"]) > 0 else "OFF"
                    send_telegram_alert(
                        event["title"],
                        f"Strategy: {strat_name}\nContract: {chosen['contract_symbol']} ({eff_lots} Lot)\n"
                        f"Limit Buy @ Best Ask: ₹{entry_px:.2f} (Δ {chosen['delta']:+.2f})\n"
                        f"Bid/Ask: ₹{bid_px:.2f} / ₹{ask_px:.2f} | Spread: {sp_pct:.2f}% (≤0.5% ✅)\n"
                        f"SL (-{cfg['sl_pct']:g}%): ₹{sl_ltp} | Target (+{cfg['target_pct']:g}%): ₹{tg_ltp}\n"
                        f"Spot: ₹{live_spot or 0:.0f} | ATM IV: {atm_iv_pct:.1f}% (Δ30m {live_iv_chg_30m:+.2f}%)\n"
                        f"Reason: {brk_reason}",
                        db_path=db_path,
                    )
                except Exception:
                    pass

    # 5. Compute live 1-Month Paper Track Record of all Auto-Bot trades!
    with _connect(db_path) as conn:
        bot_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_positions WHERE notes LIKE '%[AUTO-SD1-KAMA]%' OR notes LIKE '%[AUTO-BOT:%' ORDER BY id DESC"
            ).fetchall()
        ]
    closed_b = [r for r in bot_rows if r["status"] == "CLOSED"]
    wins_b = sum(1 for r in closed_b if float(r["pnl_inr"] or 0.0) > 0)
    tot_pnl_b = round(sum(float(r["pnl_inr"] or 0.0) for r in bot_rows), 2)
    bot_stats = {
        "total_trades": len(bot_rows),
        "closed_trades": len(closed_b),
        "open_trades": len(bot_rows) - len(closed_b),
        "wins": wins_b,
        "losses": len(closed_b) - wins_b,
        "win_rate_pct": round(wins_b / len(closed_b) * 100.0, 1) if closed_b else 0.0,
        "total_pnl_inr": tot_pnl_b,
    }

    playbook = list_bot_playbook_strategies(db_path=db_path)
    active_pb = next((p for p in playbook if p["code"] == strat_code), None)

    return {
        "status": "ok",
        "config": get_auto_sd1_bot_config(db_path=db_path),
        "active_playbook": active_pb,
        "playbook": playbook,
        "telegram": _safe_tg_cfg(db_path),
        "bot_status": bot_status,
        "status_detail": status_detail,
        "live": {
            "symbol": sym,
            "spot": round(live_spot, 2) if live_spot is not None else None,
            "kama": kama_val,
            "supertrend": "UP" if st_dir_val == 1 else ("DOWN" if st_dir_val == -1 else "FLAT"),
            "rsi": rsi_val,
            "adx": adx_val,
            "atm_iv_pct": round(atm_iv_pct, 2),
            "iv_chg_30m": live_iv_chg_30m,
            "iv_ref_30m": ref_iv_30m,
            "iv_data_source": iv_data_source,
            "sd_20d_pct": sd_pct,
            "sd1_pts": sd1_pts,
            "sd1_high": sd1_hi,
            "sd1_low": sd1_lo,
            "anchor_close": sd_prof.get("anchor_close"),
            "target_ce": target_ce,
            "target_pe": target_pe,
            "time_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        },
        "active_position": active_pos,
        "event": event,
        "bot_stats": bot_stats,
    }


# ---------------------------------------------------------------------------
# Capital Ledger (Deposits / Withdrawals) & Exact Excel-Compatible Live XIRR
# ---------------------------------------------------------------------------


def compute_xirr(cashflows: list[tuple[date, float]]) -> float | None:
    """Compute exact annualized XIRR % (Excel-compatible: sum(CF_i / (1+r)^((d_i-d_0)/365)) = 0).

    Convention: Deposits into trading account are NEGATIVE (-amount); Withdrawals and the
    current ending Portfolio Value are POSITIVE (+amount). Returns percentage (e.g. 31.42) or None.
    """
    if not cashflows or len(cashflows) < 2:
        return None
    ordered = sorted(cashflows, key=lambda x: x[0])
    d0 = ordered[0][0]
    span_days = (ordered[-1][0] - d0).days
    if span_days < 1:
        return None
    has_neg = any(a < 0 for _, a in ordered)
    has_pos = any(a > 0 for _, a in ordered)
    if not (has_neg and has_pos):
        return None

    t_yrs = [((d - d0).days / 365.0) for d, _ in ordered]
    amts = [float(a) for _, a in ordered]

    def _npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 1e-9:
            return float("inf")
        tot = 0.0
        for cf, ty in zip(amts, t_yrs):
            tot += cf / (base ** ty)
        return tot

    # Find a valid sign-change bracket cleanly across [-0.99, +50.0] (-99% to +5000% annualized)
    grid = [-0.99, -0.90, -0.75, -0.50, -0.25, -0.10, 0.0, 0.05, 0.15, 0.30, 0.60, 1.0, 2.0, 5.0, 15.0, 50.0]
    lo = hi = None
    f_lo = None
    for r in grid:
        fv = _npv(r)
        if abs(fv) < 1e-7:
            return round(r * 100.0, 2)
        if f_lo is not None and ((f_lo > 0 and fv < 0) or (f_lo < 0 and fv > 0)):
            hi = r
            break
        lo = r
        f_lo = fv

    if lo is None or hi is None:
        return None

    # Guaranteed-convergence bisection (80 iterations -> ~1e-24 precision!)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = _npv(mid)
        if abs(f_mid) < 1e-8 or abs(hi - lo) < 1e-10:
            return round(mid * 100.0, 2)
        if (f_lo > 0 and f_mid > 0) or (f_lo < 0 and f_mid < 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return round(0.5 * (lo + hi) * 100.0, 2)


def add_capital_cashflow(
    *,
    tx_type: str,
    amount_inr: float,
    tx_date: str | None = None,
    notes: str = "",
    db_path: Path | str | None = None,
) -> dict:
    """Log a Capital Deposit or Withdrawal into `paper_capital_ledger` (SQLite)."""
    tt = str(tx_type or "").upper().strip()
    if tt not in ("DEPOSIT", "WITHDRAWAL"):
        raise ValueError("Transaction type must be DEPOSIT or WITHDRAWAL.")
    amt = float(amount_inr)
    if amt <= 0:
        raise ValueError("Amount (₹) must be greater than 0.")
    d_str = str(tx_date or datetime.now(IST).date().isoformat()).strip()[:10]
    try:
        date.fromisoformat(d_str)
    except ValueError as exc:
        raise ValueError(f"Invalid date '{d_str}'. Use YYYY-MM-DD.") from exc
    now_iso = datetime.now(IST).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO paper_capital_ledger (tx_date, tx_type, amount_inr, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (d_str, tt, round(amt, 2), str(notes or "")[:200], now_iso),
        )
        eid = cur.lastrowid
        conn.commit()
        return dict(conn.execute("SELECT * FROM paper_capital_ledger WHERE id = ?", (eid,)).fetchone())


def delete_capital_cashflow(entry_id: int, db_path: Path | str | None = None) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM paper_capital_ledger WHERE id = ?", (int(entry_id),))
        conn.commit()
        return cur.rowcount > 0


def get_capital_xirr_summary(
    *,
    total_pnl_inr: float | None = None,
    today_date: date | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Compute Net Contributed Capital, Current Account Equity, Simple Return %, CAGR %, and Live XIRR %."""
    today = today_date or datetime.now(IST).date()
    with _connect(db_path) as conn:
        entries = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_capital_ledger ORDER BY tx_date ASC, id ASC").fetchall()
        ]
        if total_pnl_inr is None:
            row_tot = conn.execute("SELECT COALESCE(SUM(pnl_inr), 0.0) AS tot FROM paper_positions").fetchone()
            pnl_v = float(row_tot["tot"] or 0.0) if row_tot else 0.0
        else:
            pnl_v = float(total_pnl_inr)

    tot_dep = round(sum(float(e["amount_inr"]) for e in entries if e["tx_type"] == "DEPOSIT"), 2)
    tot_wdr = round(sum(float(e["amount_inr"]) for e in entries if e["tx_type"] == "WITHDRAWAL"), 2)
    net_inv = round(tot_dep - tot_wdr, 2)
    cur_equity = round(net_inv + pnl_v, 2)
    simple_ret = round((pnl_v / net_inv) * 100.0, 2) if net_inv > 0 else None

    days_active = 0
    xirr_pct = None
    cagr_pct = None
    xirr_note = "Add your initial Deposit (e.g. ₹2,00,000) to track live XIRR & CAGR automatically!"

    if entries:
        first_d = date.fromisoformat(entries[0]["tx_date"])
        days_active = max(0, (today - first_d).days)
        cfs: list[tuple[date, float]] = []
        for e in entries:
            d_obj = date.fromisoformat(e["tx_date"])
            amt = float(e["amount_inr"])
            cfs.append((d_obj, -amt if e["tx_type"] == "DEPOSIT" else amt))
        # Final valuation cashflow on today (or max date if a future date was entered)
        val_date = max(today, max(d for d, _ in cfs))
        if cur_equity > 0:
            cfs.append((val_date, cur_equity))
            xirr_pct = compute_xirr(cfs)

        if net_inv > 0 and cur_equity > 0 and days_active >= 7:
            ratio = cur_equity / net_inv
            cagr_pct = round(((ratio ** (365.0 / days_active)) - 1.0) * 100.0, 2)

        if days_active < 1:
            xirr_note = "Deposit dated today (0 days elapsed) — XIRR activates from Day 1 onward (or backdate your first deposit date to compute immediately!)."
        elif days_active < 15:
            xirr_note = f"Short window ({days_active}d active) — annualized XIRR stabilizes cleanly after 30+ trading days."
        else:
            xirr_note = f"True cashflow-weighted XIRR across {len(entries)} deposit/withdrawal event(s) over {days_active} calendar days."

    return {
        "total_deposited_inr": tot_dep,
        "total_withdrawn_inr": tot_wdr,
        "net_invested_inr": net_inv,
        "total_pnl_inr": round(pnl_v, 2),
        "current_equity_inr": cur_equity,
        "simple_return_pct": simple_ret,
        "cagr_pct": cagr_pct,
        "xirr_pct": xirr_pct,
        "days_active": days_active,
        "xirr_note": xirr_note,
        "entries": list(reversed(entries)),
    }


def export_capital_ledger_csv(db_path: Path | str | None = None) -> str:
    summary = get_capital_xirr_summary(db_path=db_path)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Date", "Type", "Amount_INR", "Signed_Cashflow_For_Excel_XIRR", "Notes"])
    for e in reversed(summary["entries"]):
        signed = -float(e["amount_inr"]) if e["tx_type"] == "DEPOSIT" else float(e["amount_inr"])
        w.writerow([e["tx_date"], e["tx_type"], e["amount_inr"], round(signed, 2), e["notes"]])
    if summary["entries"]:
        w.writerow([
            datetime.now(IST).date().isoformat(),
            "CURRENT_VALUE",
            summary["current_equity_inr"],
            summary["current_equity_inr"],
            f"Live Equity (Net Inv {summary['net_invested_inr']} + PnL {summary['total_pnl_inr']}) | XIRR={summary['xirr_pct']}%",
        ])
    return buf.getvalue()
