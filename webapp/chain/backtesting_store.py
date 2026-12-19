"""Isolated Backtesting Persistence Store (`isoquant_backtest` PostgreSQL with SQLite fallback).

Connects first to the dedicated PostgreSQL database alias `backtest` (`isoquant_backtest`).
If `isoquant_backtest` has not been created yet by the PostgreSQL superuser, transparently
falls back to `~/.local/share/isoquant/isoquant_backtest.sqlite3` so backtesting works
immediately, and automatically switches to PostgreSQL `isoquant_backtest` once created.
"""

from __future__ import annotations

import csv
from datetime import datetime
import io
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from django.db import connections

IST = ZoneInfo("Asia/Kolkata")
FALLBACK_SQLITE_PATH = Path.home() / ".local/share/isoquant/isoquant_backtest.sqlite3"

_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS backtest_runs (
    id BIGSERIAL PRIMARY KEY,
    created_at TEXT NOT NULL,
    run_name TEXT NOT NULL,
    category TEXT NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    horizon TEXT NOT NULL,
    round_trip_cost_pct DOUBLE PRECISION NOT NULL,
    capital_inr DOUBLE PRECISION NOT NULL,
    total_trades INTEGER NOT NULL,
    win_rate_pct DOUBLE PRECISION,
    gross_pnl_pct DOUBLE PRECISION NOT NULL,
    cost_pnl_pct DOUBLE PRECISION NOT NULL,
    net_pnl_pct DOUBLE PRECISION NOT NULL,
    net_pnl_inr DOUBLE PRECISION NOT NULL,
    max_drawdown_pct DOUBLE PRECISION NOT NULL,
    profit_factor DOUBLE PRECISION NOT NULL,
    params_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    id BIGSERIAL PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    exit_time TEXT NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    exit_price DOUBLE PRECISION NOT NULL,
    gross_pct DOUBLE PRECISION NOT NULL,
    cost_pct DOUBLE PRECISION NOT NULL,
    net_pct DOUBLE PRECISION NOT NULL,
    cum_net_pct DOUBLE PRECISION NOT NULL,
    net_inr DOUBLE PRECISION NOT NULL,
    adjustments TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_bt_trades_run_id ON backtest_trades(run_id);
"""

_SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS backtest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    run_name TEXT NOT NULL,
    category TEXT NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    horizon TEXT NOT NULL,
    round_trip_cost_pct REAL NOT NULL,
    capital_inr REAL NOT NULL,
    total_trades INTEGER NOT NULL,
    win_rate_pct REAL,
    gross_pnl_pct REAL NOT NULL,
    cost_pnl_pct REAL NOT NULL,
    net_pnl_pct REAL NOT NULL,
    net_pnl_inr REAL NOT NULL,
    max_drawdown_pct REAL NOT NULL,
    profit_factor REAL NOT NULL,
    params_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    exit_time TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    gross_pct REAL NOT NULL,
    cost_pct REAL NOT NULL,
    net_pct REAL NOT NULL,
    cum_net_pct REAL NOT NULL,
    net_inr REAL NOT NULL,
    adjustments TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_bt_trades_run_id ON backtest_trades(run_id);
"""


def _try_pg_connection(force_sqlite: Path | str | None = None):
    if force_sqlite is not None:
        return None
    try:
        conn = connections["backtest"]
        with conn.cursor() as cur:
            cur.execute(_PG_SCHEMA_SQL)
        return conn
    except Exception:
        return None


def _connect_sqlite(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else FALLBACK_SQLITE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(_SQLITE_SCHEMA_SQL)
    conn.commit()
    return conn


def get_backtest_storage_info(sqlite_path: Path | str | None = None) -> dict:
    pg = _try_pg_connection(force_sqlite=sqlite_path)
    if pg is not None:
        with pg.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM backtest_runs;")
            runs_n = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM backtest_trades;")
            trades_n = int(cur.fetchone()[0])
        return {
            "backend": "postgresql",
            "database": "isoquant_backtest",
            "runs_count": runs_n,
            "trades_count": trades_n,
            "pg_ready": True,
        }
    with _connect_sqlite(sqlite_path) as conn:
        runs_n = int(conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0])
        trades_n = int(conn.execute("SELECT COUNT(*) FROM backtest_trades").fetchone()[0])
    return {
        "backend": "sqlite_fallback",
        "database": str(Path(sqlite_path) if sqlite_path else FALLBACK_SQLITE_PATH),
        "runs_count": runs_n,
        "trades_count": trades_n,
        "pg_ready": False,
        "pg_setup_hint": "sudo -u postgres createdb -O banknifty_app isoquant_backtest",
    }


def save_backtest_run(result: dict, *, sqlite_path: Path | str | None = None) -> tuple[int, str]:
    """Save a completed backtest run & all trades; returns (run_id, backend_used)."""
    now_iso = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    m = result.get("metrics") or {}
    p = result.get("params") or {}
    trades = result.get("trades") or []

    run_vals = (
        now_iso,
        str(result.get("run_name") or f"{p.get('category')}:{p.get('strategy')}"),
        str(p.get("category") or ""),
        str(p.get("strategy") or ""),
        str(p.get("symbol") or ""),
        str(p.get("timeframe") or "1h"),
        str(p.get("horizon") or "1m"),
        float(p.get("round_trip_cost_pct") or 0.14),
        float(p.get("capital_inr") or 200000.0),
        int(m.get("total_trades") or 0),
        m.get("win_rate_pct"),
        float(m.get("gross_pnl_pct") or 0.0),
        float(m.get("cost_pnl_pct") or 0.0),
        float(m.get("net_pnl_pct") or 0.0),
        float(m.get("net_pnl_inr") or 0.0),
        float(m.get("max_drawdown_pct") or 0.0),
        float(m.get("profit_factor") or 0.0),
        json.dumps(p),
        json.dumps(
            {
                "metrics": m,
                "cost_sensitivity": result.get("cost_sensitivity") or [],
                "period_breakdown": result.get("period_breakdown") or {},
                "per_scrip_summary": result.get("per_scrip_summary") or [],
            }
        ),
    )

    pg = _try_pg_connection(force_sqlite=sqlite_path)
    if pg is not None:
        with pg.cursor() as cur:
            cur.execute(
                """
                INSERT INTO backtest_runs (
                    created_at, run_name, category, strategy, symbol, timeframe, horizon,
                    round_trip_cost_pct, capital_inr, total_trades, win_rate_pct,
                    gross_pnl_pct, cost_pnl_pct, net_pnl_pct, net_pnl_inr,
                    max_drawdown_pct, profit_factor, params_json, summary_json
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING id;
                """,
                run_vals,
            )
            run_id = int(cur.fetchone()[0])
            for t in trades:
                cur.execute(
                    """
                    INSERT INTO backtest_trades (
                        run_id, symbol, strategy, direction, entry_time, exit_time,
                        entry_price, exit_price, gross_pct, cost_pct, net_pct,
                        cum_net_pct, net_inr, adjustments, notes
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
                    """,
                    (
                        run_id,
                        str(t.get("symbol") or ""),
                        str(t.get("strategy") or ""),
                        str(t.get("direction") or ""),
                        str(t.get("entry_time") or ""),
                        str(t.get("exit_time") or ""),
                        float(t.get("entry_price") or 0.0),
                        float(t.get("exit_price") or 0.0),
                        float(t.get("gross_pct") or 0.0),
                        float(t.get("cost_pct") or 0.0),
                        float(t.get("net_pct") or 0.0),
                        float(t.get("cum_net_pct") or 0.0),
                        float(t.get("net_inr") or 0.0),
                        str(t.get("adjustments") or ""),
                        str(t.get("notes") or ""),
                    ),
                )
        return run_id, "postgresql:isoquant_backtest"

    with _connect_sqlite(sqlite_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO backtest_runs (
                created_at, run_name, category, strategy, symbol, timeframe, horizon,
                round_trip_cost_pct, capital_inr, total_trades, win_rate_pct,
                gross_pnl_pct, cost_pnl_pct, net_pnl_pct, net_pnl_inr,
                max_drawdown_pct, profit_factor, params_json, summary_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            run_vals,
        )
        run_id = int(cur.lastrowid)
        conn.executemany(
            """
            INSERT INTO backtest_trades (
                run_id, symbol, strategy, direction, entry_time, exit_time,
                entry_price, exit_price, gross_pct, cost_pct, net_pct,
                cum_net_pct, net_inr, adjustments, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    run_id,
                    str(t.get("symbol") or ""),
                    str(t.get("strategy") or ""),
                    str(t.get("direction") or ""),
                    str(t.get("entry_time") or ""),
                    str(t.get("exit_time") or ""),
                    float(t.get("entry_price") or 0.0),
                    float(t.get("exit_price") or 0.0),
                    float(t.get("gross_pct") or 0.0),
                    float(t.get("cost_pct") or 0.0),
                    float(t.get("net_pct") or 0.0),
                    float(t.get("cum_net_pct") or 0.0),
                    float(t.get("net_inr") or 0.0),
                    str(t.get("adjustments") or ""),
                    str(t.get("notes") or ""),
                )
                for t in trades
            ],
        )
        conn.commit()
    return run_id, "sqlite_fallback"


def list_backtest_runs(limit: int = 40, *, sqlite_path: Path | str | None = None) -> list[dict]:
    cols = [
        "id", "created_at", "run_name", "category", "strategy", "symbol",
        "timeframe", "horizon", "round_trip_cost_pct", "capital_inr",
        "total_trades", "win_rate_pct", "gross_pnl_pct", "cost_pnl_pct",
        "net_pnl_pct", "net_pnl_inr", "max_drawdown_pct", "profit_factor",
    ]
    pg = _try_pg_connection(force_sqlite=sqlite_path)
    if pg is not None:
        with pg.cursor() as cur:
            cur.execute(
                f"SELECT {','.join(cols)} FROM backtest_runs ORDER BY id DESC LIMIT %s;",
                (int(limit),),
            )
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    with _connect_sqlite(sqlite_path) as conn:
        rows = conn.execute(
            f"SELECT {','.join(cols)} FROM backtest_runs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]


def get_backtest_run_detail(run_id: int, *, sqlite_path: Path | str | None = None) -> dict | None:
    run_cols = [
        "id", "created_at", "run_name", "category", "strategy", "symbol",
        "timeframe", "horizon", "round_trip_cost_pct", "capital_inr",
        "total_trades", "win_rate_pct", "gross_pnl_pct", "cost_pnl_pct",
        "net_pnl_pct", "net_pnl_inr", "max_drawdown_pct", "profit_factor",
        "params_json", "summary_json",
    ]
    tr_cols = [
        "id", "symbol", "strategy", "direction", "entry_time", "exit_time",
        "entry_price", "exit_price", "gross_pct", "cost_pct", "net_pct",
        "cum_net_pct", "net_inr", "adjustments", "notes",
    ]
    pg = _try_pg_connection(force_sqlite=sqlite_path)
    if pg is not None:
        with pg.cursor() as cur:
            cur.execute(f"SELECT {','.join(run_cols)} FROM backtest_runs WHERE id = %s;", (int(run_id),))
            r = cur.fetchone()
            if r is None:
                return None
            run = dict(zip(run_cols, r))
            cur.execute(f"SELECT {','.join(tr_cols)} FROM backtest_trades WHERE run_id = %s ORDER BY id ASC;", (int(run_id),))
            trades = [dict(zip(tr_cols, tr)) for tr in cur.fetchall()]
    else:
        with _connect_sqlite(sqlite_path) as conn:
            r = conn.execute(f"SELECT {','.join(run_cols)} FROM backtest_runs WHERE id = ?", (int(run_id),)).fetchone()
            if r is None:
                return None
            run = dict(r)
            tr_rows = conn.execute(
                f"SELECT {','.join(tr_cols)} FROM backtest_trades WHERE run_id = ? ORDER BY id ASC",
                (int(run_id),),
            ).fetchall()
            trades = [dict(x) for x in tr_rows]

    run["params"] = json.loads(run.pop("params_json") or "{}")
    summary = json.loads(run.pop("summary_json") or "{}")
    run["summary"] = summary
    run["trades"] = trades
    return run


def export_backtest_run_csv(run_id: int, *, sqlite_path: Path | str | None = None) -> str | None:
    detail = get_backtest_run_detail(run_id, sqlite_path=sqlite_path)
    if detail is None:
        return None
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["# ISOQUANT Backtest Report", detail["run_name"], f"Run ID: {detail['id']}", f"Created: {detail['created_at']}"])
    w.writerow([
        "Category", detail["category"], "Strategy", detail["strategy"],
        "Symbol", detail["symbol"], "Timeframe", detail["timeframe"],
        "Horizon", detail["horizon"], "Trading Cost RT %", detail["round_trip_cost_pct"],
        "Gross %", detail["gross_pnl_pct"], "Cost %", detail["cost_pnl_pct"],
        "Net %", detail["net_pnl_pct"], "Net INR", detail["net_pnl_inr"],
        "Win Rate %", detail["win_rate_pct"], "Max DD %", detail["max_drawdown_pct"],
    ])
    w.writerow([])
    w.writerow([
        "Trade #", "Symbol", "Strategy", "Direction / Legs",
        "Entry Time (IST)", "Exit Time (IST)", "Entry Price", "Exit Price",
        "Gross %", "Trading Cost %", "Net %", "Cumulative Net %",
        "Net P&L (INR)", "Adjustments", "Notes",
    ])
    for idx, t in enumerate(detail["trades"], start=1):
        w.writerow([
            idx, t["symbol"], t["strategy"], t["direction"],
            t["entry_time"], t["exit_time"], t["entry_price"], t["exit_price"],
            t["gross_pct"], t["cost_pct"], t["net_pct"], t["cum_net_pct"],
            t["net_inr"], t["adjustments"], t["notes"],
        ])
    return buf.getvalue()
