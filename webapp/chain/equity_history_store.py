"""Isolated 1-minute & daily NSE Cash Equity history store for BANKNIFTY's 11 component stocks.

- Strictly scoped to the 11 BANKNIFTY component banking stocks (no outside symbols).
- Stored in an independent SQLite database (`~/.local/share/isoquant/equity_1m_history.sqlite3`)
  so zero existing PostgreSQL schemas or dashboards are touched.
- Uses read-only Fyers v3 `history()` API with shared cross-process pacing (`_wait_for_fyers_request_slot`).
- Supports 1-year chunked backfill (95-day chunks) and fast incremental daily catch-up via checkpoints.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone as dt_timezone
import os
from pathlib import Path
import sqlite3
import time
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fyers_apiv3 import fyersModel

from .fyers_client import SYMBOL_MAP, _is_rate_limit_error, _wait_for_fyers_request_slot

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_EQUITY_DB_PATH = Path.home() / ".local/share/isoquant/equity_1m_history.sqlite3"
FYERS_PROJECT_ROOT = Path("/home/manish/trading_project")

# Explicitly restricted to BANKNIFTY's 11 banking component stocks ONLY
BANKNIFTY_COMPONENT_EQUITIES = (
    "AXISBANK",
    "BANKBARODA",
    "CANBK",
    "FEDERALBNK",
    "HDFCBANK",
    "ICICIBANK",
    "IDFCFIRSTB",
    "INDUSINDBK",
    "KOTAKBANK",
    "PNB",
    "SBIN",
)

CHUNK_DAYS_1M = 90  # Safely within Fyers 100-day limit for 1-minute resolution
RETRY_DELAYS = (2, 4, 8)


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_EQUITY_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=20.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS equity_candles_1m (
            symbol TEXT NOT NULL,
            ts_epoch INTEGER NOT NULL,
            ts_ist TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (symbol, ts_epoch)
        );

        CREATE INDEX IF NOT EXISTS idx_eq_1m_sym_ts
            ON equity_candles_1m(symbol, ts_epoch DESC);

        CREATE TABLE IF NOT EXISTS equity_candles_1d (
            symbol TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL DEFAULT 0,
            bar_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (symbol, trade_date)
        );

        CREATE TABLE IF NOT EXISTS equity_checkpoints (
            symbol TEXT PRIMARY KEY,
            provider_symbol TEXT NOT NULL,
            first_ts_epoch INTEGER,
            last_ts_epoch INTEGER,
            total_1m_rows INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'PENDING',
            last_error TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.commit()


def _get_fyers_client():
    load_dotenv(FYERS_PROJECT_ROOT / ".env", override=False)
    client_id = os.getenv("FYERS_APP_ID")
    access_file = FYERS_PROJECT_ROOT / "access.txt"
    token = access_file.read_text(encoding="utf-8").strip() if access_file.exists() else ""
    if not client_id or not token:
        raise RuntimeError("Fyers credentials or ~/trading_project/access.txt missing.")
    return fyersModel.FyersModel(client_id=client_id, token=token, log_path=None)


def _fetch_fyers_1m_chunk(fyers, provider_symbol: str, start_d: date, end_d: date) -> list[list]:
    payload = {
        "symbol": provider_symbol,
        "resolution": "1",
        "date_format": "1",
        "range_from": start_d.isoformat(),
        "range_to": end_d.isoformat(),
        "cont_flag": "1",
    }
    last_err = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        _wait_for_fyers_request_slot()
        resp = fyers.history(payload)
        if isinstance(resp, dict) and resp.get("s") == "ok":
            return resp.get("candles") or []
        if isinstance(resp, dict) and resp.get("s") == "no_data":
            return []
        last_err = resp
        if _is_rate_limit_error(data=resp) and attempt < len(RETRY_DELAYS):
            time.sleep(RETRY_DELAYS[attempt])
            continue
        break
    raise RuntimeError(f"Fyers history failed for {provider_symbol} ({start_d}..{end_d}): {last_err}")


def _rebuild_daily_bars_for_symbol(conn: sqlite3.Connection, symbol: str) -> int:
    """Aggregate 1m candles into daily OHLCV bars in equity_candles_1d."""
    rows = conn.execute(
        """
        SELECT substr(ts_ist, 1, 10) AS d, ts_epoch, open, high, low, close, volume
        FROM equity_candles_1m
        WHERE symbol = ?
        ORDER BY ts_epoch ASC
        """,
        (symbol,),
    ).fetchall()
    if not rows:
        return 0

    by_day = {}
    for r in rows:
        d = r["d"]
        slot = by_day.get(d)
        if slot is None:
            by_day[d] = {
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": int(r["volume"] or 0),
                "count": 1,
            }
        else:
            slot["high"] = max(slot["high"], r["high"])
            slot["low"] = min(slot["low"], r["low"])
            slot["close"] = r["close"]
            slot["volume"] += int(r["volume"] or 0)
            slot["count"] += 1

    conn.executemany(
        """
        INSERT OR REPLACE INTO equity_candles_1d
            (symbol, trade_date, open, high, low, close, volume, bar_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (symbol, d, v["open"], v["high"], v["low"], v["close"], v["volume"], v["count"])
            for d, v in sorted(by_day.items())
        ],
    )
    return len(by_day)


def collect_equity_1m_history(
    *,
    symbols: list[str] | tuple[str, ...] = BANKNIFTY_COMPONENT_EQUITIES,
    days: int = 365,
    apply: bool = False,
    force_full: bool = False,
    db_path: Path | str | None = None,
    fyers_client=None,
    progress_cb=None,
) -> dict:
    """Backfill or incrementally update 1-minute cash equity candles for the 11 BANKNIFTY stocks."""
    clean_syms = []
    for s in symbols:
        su = str(s).upper().strip()
        if su not in BANKNIFTY_COMPONENT_EQUITIES:
            raise ValueError(
                f"Unsupported symbol {su!r}. Only BANKNIFTY's 11 component stocks are allowed: "
                + ", ".join(BANKNIFTY_COMPONENT_EQUITIES)
            )
        if su not in clean_syms:
            clean_syms.append(su)

    today_ist = datetime.now(IST).date()
    default_start = today_ist - timedelta(days=max(1, int(days)))
    fyers = fyers_client or (_get_fyers_client() if apply else None)

    per_symbol = []
    total_inserted = 0

    with _connect(db_path) as conn:
        for sym in clean_syms:
            provider_sym = SYMBOL_MAP.get(sym) or f"NSE:{sym}-EQ"
            cp = conn.execute(
                "SELECT last_ts_epoch FROM equity_checkpoints WHERE symbol = ?", (sym,)
            ).fetchone()
            if not force_full and cp and cp["last_ts_epoch"]:
                last_dt = datetime.fromtimestamp(int(cp["last_ts_epoch"]), tz=dt_timezone.utc).astimezone(IST).date()
                # Overlap by 2 days to cleanly fill any partial final day
                start_d = max(default_start, last_dt - timedelta(days=2))
            else:
                start_d = default_start

            chunks = []
            cur = start_d
            while cur <= today_ist:
                chunk_end = min(today_ist, cur + timedelta(days=CHUNK_DAYS_1M - 1))
                chunks.append((cur, chunk_end))
                cur = chunk_end + timedelta(days=1)

            if not apply:
                per_symbol.append(
                    {
                        "symbol": sym,
                        "provider_symbol": provider_sym,
                        "start": start_d.isoformat(),
                        "end": today_ist.isoformat(),
                        "chunks": len(chunks),
                        "inserted": 0,
                        "status": "DRY_RUN",
                    }
                )
                continue

            sym_inserted = 0
            sym_received = 0
            err_msg = ""
            try:
                for c_start, c_end in chunks:
                    candles = _fetch_fyers_1m_chunk(fyers, provider_sym, c_start, c_end)
                    sym_received += len(candles)
                    batch = []
                    for row in candles:
                        if len(row) < 6:
                            continue
                        ts_ep = int(row[0])
                        o, h, l, c, vol = float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(row[5] or 0)
                        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
                            continue
                        ts_ist_str = datetime.fromtimestamp(ts_ep, tz=dt_timezone.utc).astimezone(IST).strftime("%Y-%m-%d %H:%M:%S")
                        batch.append((sym, ts_ep, ts_ist_str, o, h, l, c, max(0, vol)))
                    if batch:
                        before = conn.total_changes
                        conn.executemany(
                            """
                            INSERT OR IGNORE INTO equity_candles_1m
                                (symbol, ts_epoch, ts_ist, open, high, low, close, volume)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            batch,
                        )
                        sym_inserted += conn.total_changes - before

                daily_count = _rebuild_daily_bars_for_symbol(conn, sym)
                agg = conn.execute(
                    "SELECT COUNT(*) AS n, MIN(ts_epoch) AS mn, MAX(ts_epoch) AS mx FROM equity_candles_1m WHERE symbol = ?",
                    (sym,),
                ).fetchone()
                now_iso = datetime.now(IST).isoformat()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO equity_checkpoints
                        (symbol, provider_symbol, first_ts_epoch, last_ts_epoch, total_1m_rows, status, last_error, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'OK', '', ?)
                    """,
                    (sym, provider_sym, agg["mn"], agg["mx"], agg["n"], now_iso),
                )
                conn.commit()
                total_inserted += sym_inserted
                info = {
                    "symbol": sym,
                    "provider_symbol": provider_sym,
                    "start": start_d.isoformat(),
                    "end": today_ist.isoformat(),
                    "chunks": len(chunks),
                    "received": sym_received,
                    "inserted": sym_inserted,
                    "total_1m_rows": int(agg["n"]),
                    "daily_bars": daily_count,
                    "status": "OK",
                }
            except Exception as exc:
                err_msg = str(exc)
                now_iso = datetime.now(IST).isoformat()
                conn.execute(
                    """
                    INSERT INTO equity_checkpoints (symbol, provider_symbol, status, last_error, updated_at)
                    VALUES (?, ?, 'ERROR', ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET status='ERROR', last_error=excluded.last_error, updated_at=excluded.updated_at
                    """,
                    (sym, provider_sym, err_msg[:400], now_iso),
                )
                conn.commit()
                info = {
                    "symbol": sym,
                    "provider_symbol": provider_sym,
                    "start": start_d.isoformat(),
                    "end": today_ist.isoformat(),
                    "chunks": len(chunks),
                    "inserted": sym_inserted,
                    "status": "ERROR",
                    "error": err_msg,
                }
            per_symbol.append(info)
            if progress_cb:
                progress_cb(info)

    return {
        "status": "ok",
        "applied": bool(apply),
        "days": int(days),
        "total_inserted": total_inserted,
        "symbols": per_symbol,
    }


def get_latest_equity_quote(symbol: str, db_path: Path | str | None = None) -> dict | None:
    """Return latest stored -EQ cash price & day change % from equity_1m_history.sqlite3 (read-only)."""
    sym = str(symbol).upper().strip()
    if sym not in BANKNIFTY_COMPONENT_EQUITIES:
        return None
    path = Path(db_path) if db_path is not None else DEFAULT_EQUITY_DB_PATH
    if not path.exists():
        return None
    with _connect(path) as conn:
        latest = conn.execute(
            "SELECT close, ts_ist FROM equity_candles_1m WHERE symbol = ? ORDER BY ts_epoch DESC LIMIT 1",
            (sym,),
        ).fetchone()
        if latest is None:
            return None
        lp = float(latest["close"])
        days = conn.execute(
            "SELECT close, trade_date FROM equity_candles_1d WHERE symbol = ? ORDER BY trade_date DESC LIMIT 2",
            (sym,),
        ).fetchall()
        prev_close = float(days[1]["close"]) if len(days) >= 2 else (float(days[0]["close"]) if days else lp)
        chp = round((lp - prev_close) / prev_close * 100.0, 2) if prev_close > 0 else 0.0
        return {
            "lp": round(lp, 2),
            "prev_close": round(prev_close, 2),
            "chp": chp,
            "ts_ist": latest["ts_ist"],
            "source": "EQUITY_DB_1M",
        }


def get_equity_db_summary(db_path: Path | str | None = None) -> list[dict]:
    """Return stored row counts and date coverage for all 11 BANKNIFTY component stocks."""
    path = Path(db_path) if db_path is not None else DEFAULT_EQUITY_DB_PATH
    if not path.exists():
        return []
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM equity_checkpoints ORDER BY symbol ASC"
        ).fetchall()
        out = []
        for r in rows:
            first_ist = (
                datetime.fromtimestamp(int(r["first_ts_epoch"]), tz=dt_timezone.utc).astimezone(IST).strftime("%Y-%m-%d %H:%M")
                if r["first_ts_epoch"] else None
            )
            last_ist = (
                datetime.fromtimestamp(int(r["last_ts_epoch"]), tz=dt_timezone.utc).astimezone(IST).strftime("%Y-%m-%d %H:%M")
                if r["last_ts_epoch"] else None
            )
            out.append(
                {
                    "symbol": r["symbol"],
                    "provider_symbol": r["provider_symbol"],
                    "total_1m_rows": int(r["total_1m_rows"] or 0),
                    "first_ist": first_ist,
                    "last_ist": last_ist,
                    "status": r["status"],
                }
            )
        return out
