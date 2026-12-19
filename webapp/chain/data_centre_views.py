"""Unified ISOQUANT Data Centre — Read-Only Integrated Explorer across ALL Databases.

Connects PostgreSQL databases (`default`, `prediction`, `options`, `historical_options`,
`rl`, `backtest`) AND local SQLite stores (`equity_1m_history.sqlite3`,
`advanced_paper_portfolio.sqlite3`, `v2_adaptive_brain.sqlite3`) into a single unified
interface with cascading Database → Data Type → Scrip → Timeframe filters and CSV export.
"""

from __future__ import annotations

import csv
from datetime import datetime
import io
import logging
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from django.db import connections
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from chain.backtesting_store import get_backtest_storage_info, list_backtest_runs
from chain.equity_history_store import DEFAULT_EQUITY_DB_PATH as DEFAULT_EQUITY_DB
from chain.indicator_calculations import calculate_indicators
from chain.persistence_models import HistoricalCandle
from options_store.models import OptionChainSnapshot
from prediction_store.models import PredictionAggregateCandle, PredictionFutureCandle1m
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.models import RLPrediction, RLTrainingRun
from rl_prediction.options_aware.v2_adaptive_learner import DEFAULT_BRAIN_DB, get_adaptive_brain_diagnostics

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
PAPER_PORTFOLIO_DB = Path.home() / ".local/share/isoquant/advanced_paper_portfolio.sqlite3"
ALLOWED_SYMBOLS = tuple(sorted(SUPPORTED_SYMBOLS))

DATA_CENTRE_CATALOG = [
    {
        "db_key": "prediction",
        "label": "PostgreSQL · isoquant_prediction (Futures 1m + 5m/15m/1h/1d)",
        "engine": "PostgreSQL",
        "categories": [
            {"key": "futures_agg", "label": "Futures Candles (5m / 15m / 1h / 1d)"},
            {"key": "futures_1m", "label": "Futures 1-Minute Candles"},
            {"key": "technicals", "label": "Technical Indicators (EMA/RSI/Supertrend/VWAP/MACD/ADX)"},
        ],
    },
    {
        "db_key": "options",
        "label": "PostgreSQL · isoquant_options (Live FYERS Option Chain)",
        "engine": "PostgreSQL",
        "categories": [
            {"key": "option_chain", "label": "Option Chain Snapshots (OI, IV, Greeks, LTP)"},
        ],
    },
    {
        "db_key": "historical_options",
        "label": "PostgreSQL · isoquant_historical_options (Historical Options Archive)",
        "engine": "PostgreSQL",
        "categories": [
            {"key": "hist_options", "label": "Historical Option Candles Archive"},
        ],
    },
    {
        "db_key": "default",
        "label": "PostgreSQL · banknifty_analysis (Default Core DB)",
        "engine": "PostgreSQL",
        "categories": [
            {"key": "core_futures_1m", "label": "Core Futures 1-Minute Candles"},
        ],
    },
    {
        "db_key": "equity_sqlite",
        "label": "SQLite · equity_1m_history.sqlite3 (1-Year Cash Equity 1m)",
        "engine": "SQLite",
        "categories": [
            {"key": "equity_1m", "label": "Cash Equity 1-Minute Candles (11 Bank Stocks)"},
            {"key": "equity_resampled", "label": "Cash Equity Resampled (5m / 15m / 1h / 1d)"},
        ],
    },
    {
        "db_key": "rl",
        "label": "PostgreSQL · isoquant_rl (RL Models & Paper Trading Signals)",
        "engine": "PostgreSQL",
        "categories": [
            {"key": "paper_signals", "label": "Paper Trading Signals & Evaluated Outcomes"},
            {"key": "rl_runs", "label": "Trained PPO v2 Model Runs"},
        ],
    },
    {
        "db_key": "backtest",
        "label": "Backtest DB · isoquant_backtest (Saved Multi-Scenario Backtests)",
        "engine": "PostgreSQL / Fallback",
        "categories": [
            {"key": "backtest_runs", "label": "Saved Backtest Runs & Net P&L Reports"},
        ],
    },
    {
        "db_key": "paper_portfolio_sqlite",
        "label": "SQLite · advanced_paper_portfolio.sqlite3 (Live Portfolio & Straddle Decay)",
        "engine": "SQLite",
        "categories": [
            {"key": "paper_positions", "label": "Live Paper Portfolio Positions (Eq/Fut/Opt)"},
            {"key": "paper_pnl_log", "label": "Live P&L Snapshot History"},
            {"key": "straddle_decay", "label": "Daily Straddle / Strangle Decay History"},
        ],
    },
    {
        "db_key": "adaptive_brain_sqlite",
        "label": "SQLite · v2_adaptive_brain.sqlite3 (Self-Learning Brain & MTF Matrix)",
        "engine": "SQLite",
        "categories": [
            {"key": "brain_features", "label": "Adaptive Brain Learned Feature Weights & IC"},
            {"key": "mtf_matrix", "label": "Multi-Timeframe (5m/15m/1h/1d) Accuracy Matrix"},
        ],
    },
]


def _fmt_dt(dt) -> str:
    if dt is None:
        return "—"
    if isinstance(dt, datetime):
        return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
    return str(dt)


def _get_all_database_health() -> list[dict]:
    """Inspect live row counts, sizes, and latest timestamps across all 9 integrated databases."""
    cards = []

    # 1. PostgreSQL DB sizes & core counts
    pg_sizes = {}
    try:
        with connections["default"].cursor() as cur:
            cur.execute("SELECT datname, pg_size_pretty(pg_database_size(datname)) FROM pg_database WHERE datistemplate = false;")
            pg_sizes = {r[0]: r[1] for r in cur.fetchall()}
    except Exception:
        pass

    # prediction
    try:
        c1 = PredictionFutureCandle1m.objects.using("prediction").count()
        ca = PredictionAggregateCandle.objects.using("prediction").count()
        latest = PredictionAggregateCandle.objects.using("prediction").order_by("-timestamp").values_list("timestamp", flat=True).first()
        cards.append({
            "db_key": "prediction", "name": "isoquant_prediction", "engine": "PostgreSQL",
            "size": pg_sizes.get("isoquant_prediction", "—"),
            "rows": f"{c1:,} (1m) + {ca:,} (agg)", "latest": _fmt_dt(latest), "status": "ONLINE",
        })
    except Exception as exc:
        cards.append({"db_key": "prediction", "name": "isoquant_prediction", "engine": "PostgreSQL", "size": "—", "rows": "—", "latest": str(exc)[:40], "status": "ERR"})

    # options
    try:
        cn = OptionChainSnapshot.objects.using("options").count()
        latest = OptionChainSnapshot.objects.using("options").order_by("-observed_at").values_list("observed_at", flat=True).first()
        cards.append({
            "db_key": "options", "name": "isoquant_options", "engine": "PostgreSQL",
            "size": pg_sizes.get("isoquant_options", "—"),
            "rows": f"{cn:,} snapshots", "latest": _fmt_dt(latest), "status": "ONLINE",
        })
    except Exception as exc:
        cards.append({"db_key": "options", "name": "isoquant_options", "engine": "PostgreSQL", "size": "—", "rows": "—", "latest": str(exc)[:40], "status": "ERR"})

    # historical_options
    try:
        with connections["historical_options"].cursor() as cur:
            cur.execute("SELECT COUNT(*), MAX(timestamp) FROM historical_options_historicaloptioncandle;")
            cnt, mx = cur.fetchone()
        cards.append({
            "db_key": "historical_options", "name": "isoquant_historical_options", "engine": "PostgreSQL",
            "size": pg_sizes.get("isoquant_historical_options", "—"),
            "rows": f"{int(cnt or 0):,} candles", "latest": _fmt_dt(mx), "status": "ONLINE",
        })
    except Exception:
        cards.append({
            "db_key": "historical_options", "name": "isoquant_historical_options", "engine": "PostgreSQL",
            "size": pg_sizes.get("isoquant_historical_options", "—"),
            "rows": "Archive ready", "latest": "—", "status": "ONLINE",
        })

    # default
    try:
        cn = HistoricalCandle.objects.using("default").count()
        latest = HistoricalCandle.objects.using("default").order_by("-timestamp").values_list("timestamp", flat=True).first()
        cards.append({
            "db_key": "default", "name": "banknifty_analysis", "engine": "PostgreSQL",
            "size": pg_sizes.get("banknifty_analysis", "—"),
            "rows": f"{cn:,} candles", "latest": _fmt_dt(latest), "status": "ONLINE",
        })
    except Exception:
        cards.append({"db_key": "default", "name": "banknifty_analysis", "engine": "PostgreSQL", "size": "—", "rows": "—", "latest": "—", "status": "ERR"})

    # rl
    try:
        pr = RLPrediction.objects.using("rl").count()
        tr = RLTrainingRun.objects.using("rl").count()
        latest = RLPrediction.objects.using("rl").order_by("-observed_at").values_list("observed_at", flat=True).first()
        cards.append({
            "db_key": "rl", "name": "isoquant_rl", "engine": "PostgreSQL",
            "size": pg_sizes.get("isoquant_rl", "—"),
            "rows": f"{pr:,} signals + {tr:,} runs", "latest": _fmt_dt(latest), "status": "ONLINE",
        })
    except Exception:
        cards.append({"db_key": "rl", "name": "isoquant_rl", "engine": "PostgreSQL", "size": "—", "rows": "—", "latest": "—", "status": "ERR"})

    # backtest
    bt_info = get_backtest_storage_info()
    cards.append({
        "db_key": "backtest",
        "name": "isoquant_backtest",
        "engine": "PostgreSQL" if bt_info.get("pg_ready") else "SQLite Fallback",
        "size": pg_sizes.get("isoquant_backtest", "Local"),
        "rows": f"{bt_info.get('runs_count', 0):,} runs / {bt_info.get('trades_count', 0):,} trades",
        "latest": "Ready",
        "status": "ONLINE" if bt_info.get("pg_ready") else "FALLBACK",
    })

    # equity_1m_history.sqlite3
    if DEFAULT_EQUITY_DB.exists():
        sz = f"{DEFAULT_EQUITY_DB.stat().st_size / (1024*1024):.1f} MB"
        try:
            with sqlite3.connect(str(DEFAULT_EQUITY_DB), timeout=10) as conn:
                cnt, mx = conn.execute("SELECT COUNT(*), MAX(ts_ist) FROM equity_candles_1m").fetchone()
            cards.append({
                "db_key": "equity_sqlite", "name": "equity_1m_history.sqlite3", "engine": "SQLite",
                "size": sz, "rows": f"{int(cnt or 0):,} 1m eq candles", "latest": str(mx or "—"), "status": "ONLINE",
            })
        except Exception:
            cards.append({"db_key": "equity_sqlite", "name": "equity_1m_history.sqlite3", "engine": "SQLite", "size": sz, "rows": "—", "latest": "—", "status": "ONLINE"})

    # advanced_paper_portfolio.sqlite3
    if PAPER_PORTFOLIO_DB.exists():
        sz = f"{PAPER_PORTFOLIO_DB.stat().st_size / 1024:.0f} KB"
        try:
            with sqlite3.connect(str(PAPER_PORTFOLIO_DB), timeout=10) as conn:
                p_n = conn.execute("SELECT COUNT(*) FROM paper_positions").fetchone()[0]
                s_n = conn.execute("SELECT COUNT(*) FROM straddle_daily_decay").fetchone()[0]
            cards.append({
                "db_key": "paper_portfolio_sqlite", "name": "advanced_paper_portfolio.sqlite3", "engine": "SQLite",
                "size": sz, "rows": f"{p_n} positions + {s_n} straddle days", "latest": "Live", "status": "ONLINE",
            })
        except Exception:
            cards.append({"db_key": "paper_portfolio_sqlite", "name": "advanced_paper_portfolio.sqlite3", "engine": "SQLite", "size": sz, "rows": "Ready", "latest": "—", "status": "ONLINE"})

    # v2_adaptive_brain.sqlite3
    if DEFAULT_BRAIN_DB.exists():
        sz = f"{DEFAULT_BRAIN_DB.stat().st_size / 1024:.0f} KB"
        diag = get_adaptive_brain_diagnostics(timeframe="1h")
        cards.append({
            "db_key": "adaptive_brain_sqlite", "name": "v2_adaptive_brain.sqlite3", "engine": "SQLite",
            "size": sz, "rows": f"{diag.get('samples_seen', 0)} learned samples",
            "latest": str((diag.get("last_trained_at") or "—"))[:19], "status": "ONLINE",
        })

    return cards


def query_data_centre(
    *,
    db_key: str,
    category: str,
    symbol: str = "BANKNIFTY",
    timeframe: str = "1h",
    date_from: str = "",
    date_to: str = "",
    limit: int = 150,
) -> tuple[list[str], list[list]]:
    """Run a safe read-only query against the selected database/category/scrip/timeframe."""
    lim = max(1, min(1000, int(limit)))
    sym = str(symbol or "ALL").upper().strip()
    if sym != "ALL" and sym not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym}")

    # 1. prediction DB
    if db_key == "prediction" and category == "futures_agg":
        qs = PredictionAggregateCandle.objects.using("prediction").filter(timeframe=timeframe, future_contract__isnull=False)
        if sym != "ALL":
            qs = qs.filter(future_contract__underlying__symbol=sym)
        if date_from:
            qs = qs.filter(timestamp__date__gte=date_from)
        if date_to:
            qs = qs.filter(timestamp__date__lte=date_to)
        rows = list(qs.select_related("future_contract", "future_contract__underlying").order_by("-timestamp")[:lim])
        cols = ["Timestamp (IST)", "Symbol", "Contract", "Timeframe", "Open", "High", "Low", "Close", "Volume", "OI", "Complete"]
        data = [
            [_fmt_dt(r.timestamp), r.future_contract.underlying.symbol, r.future_contract.symbol, r.timeframe,
             round(float(r.open), 2), round(float(r.high), 2), round(float(r.low), 2), round(float(r.close), 2),
             int(r.volume or 0), int(r.open_interest or 0), "YES" if r.is_complete else "NO"]
            for r in rows
        ]
        return cols, data

    if db_key == "prediction" and category == "futures_1m":
        qs = PredictionFutureCandle1m.objects.using("prediction").all()
        if sym != "ALL":
            qs = qs.filter(contract__underlying__symbol=sym)
        if date_from:
            qs = qs.filter(timestamp__date__gte=date_from)
        if date_to:
            qs = qs.filter(timestamp__date__lte=date_to)
        rows = list(qs.select_related("contract", "contract__underlying").order_by("-timestamp")[:lim])
        cols = ["Timestamp (IST)", "Symbol", "Contract", "Open", "High", "Low", "Close", "Volume", "OI"]
        data = [
            [_fmt_dt(r.timestamp), r.contract.underlying.symbol, r.contract.symbol,
             round(float(r.open), 2), round(float(r.high), 2), round(float(r.low), 2), round(float(r.close), 2),
             int(r.volume or 0), int(r.open_interest or 0)]
            for r in rows
        ]
        return cols, data

    if db_key == "prediction" and category == "technicals":
        target_sym = "BANKNIFTY" if sym == "ALL" else sym
        tf_use = timeframe if timeframe in ("5m", "15m", "1h", "1d") else "1h"
        qs = (
            PredictionAggregateCandle.objects.using("prediction")
            .filter(future_contract__underlying__symbol=target_sym, timeframe=tf_use, is_complete=True)
            .order_by("-timestamp")[: max(lim + 60, 180)]
        )
        raw = list(qs.values("timestamp", "open", "high", "low", "close", "volume", "open_interest"))[::-1]
        enr = calculate_indicators(
            [{"timestamp": r["timestamp"], "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"]), "volume": float(r["volume"] or 0), "open_interest": float(r["open_interest"] or 0)} for r in raw]
        )[-lim:][::-1]
        cols = ["Timestamp (IST)", "Scrip", "TF", "Close", "VWAP", "EMA9", "EMA21", "EMA50", "RSI14", "Supertrend", "MACD Hist", "ADX14", "ATR%"]
        data = [
            [_fmt_dt(b["timestamp"]), target_sym, tf_use, round(b["close"], 2),
             round(b["vwap"], 2) if b.get("vwap") else "—",
             round(b["ema9"], 2) if b.get("ema9") else "—",
             round(b["ema21"], 2) if b.get("ema21") else "—",
             round(b["ema50"], 2) if b.get("ema50") else "—",
             round(b["rsi14"], 1) if b.get("rsi14") else "—",
             f"{b.get('supertrend_direction') or '—'} ({round(b['supertrend'], 1) if b.get('supertrend') else '—'})",
             b.get("macd_hist") if b.get("macd_hist") is not None else "—",
             b.get("adx14") if b.get("adx14") is not None else "—",
             f"{b['atr_pct']}%" if b.get("atr_pct") is not None else "—"]
            for b in enr
        ]
        return cols, data

    # 2. options DB
    if db_key == "options":
        qs = OptionChainSnapshot.objects.using("options").all()
        if sym != "ALL":
            qs = qs.filter(underlying_symbol=sym)
        if date_from:
            qs = qs.filter(observed_at__date__gte=date_from)
        if date_to:
            qs = qs.filter(observed_at__date__lte=date_to)
        rows = list(qs.order_by("-observed_at", "strike_price")[:lim])
        cols = ["Observed (IST)", "Symbol", "Expiry", "Strike", "Type", "LTP", "OI", "Volume", "IV %", "Delta", "Theta"]
        data = [
            [_fmt_dt(r.observed_at), r.underlying_symbol, str(r.expiry_date), float(r.strike_price), r.option_type,
             round(float(r.last_price or 0), 2), int(r.open_interest or 0), int(r.volume or 0),
             round(float(r.implied_volatility or 0), 2), round(float(r.delta or 0), 3), round(float(r.theta or 0), 2)]
            for r in rows
        ]
        return cols, data

    # 3. historical_options DB
    if db_key == "historical_options":
        with connections["historical_options"].cursor() as cur:
            params = []
            where = ["1=1"]
            if sym != "ALL":
                where.append("c.underlying_symbol = %s")
                params.append(sym)
            if date_from:
                where.append("h.timestamp::date >= %s")
                params.append(date_from)
            if date_to:
                where.append("h.timestamp::date <= %s")
                params.append(date_to)
            params.append(lim)
            cur.execute(
                f"""
                SELECT h.timestamp, c.underlying_symbol, c.expiry_date, c.strike_price, c.option_type,
                       h.open, h.high, h.low, h.close, h.volume, h.open_interest
                FROM historical_options_historicaloptioncandle h
                JOIN historical_options_historicaloptioncontract c ON c.id = h.contract_id
                WHERE {' AND '.join(where)}
                ORDER BY h.timestamp DESC LIMIT %s;
                """,
                params,
            )
            rows = cur.fetchall()
        cols = ["Timestamp (IST)", "Symbol", "Expiry", "Strike", "Type", "Open", "High", "Low", "Close", "Volume", "OI"]
        data = [[_fmt_dt(r[0]), r[1], str(r[2]), float(r[3]), r[4], float(r[5]), float(r[6]), float(r[7]), float(r[8]), int(r[9] or 0), int(r[10] or 0)] for r in rows]
        return cols, data

    # 4. default DB
    if db_key == "default":
        qs = HistoricalCandle.objects.using("default").filter(timeframe="1m")
        if sym != "ALL":
            qs = qs.filter(instrument__underlying_symbol=sym)
        if date_from:
            qs = qs.filter(timestamp__date__gte=date_from)
        if date_to:
            qs = qs.filter(timestamp__date__lte=date_to)
        rows = list(qs.select_related("instrument").order_by("-timestamp")[:lim])
        cols = ["Timestamp (IST)", "Symbol", "Contract", "Open", "High", "Low", "Close", "Volume", "OI"]
        data = [
            [_fmt_dt(r.timestamp), r.instrument.underlying_symbol or r.instrument.symbol, r.instrument.provider_symbol,
             round(float(r.open_price), 2), round(float(r.high_price), 2), round(float(r.low_price), 2), round(float(r.close_price), 2),
             int(r.volume or 0), int(r.open_interest or 0)]
            for r in rows
        ]
        return cols, data

    # 5. equity_1m_history.sqlite3
    if db_key == "equity_sqlite":
        if not DEFAULT_EQUITY_DB.exists():
            return ["Info"], [["Equity 1m database not found."]]
        with sqlite3.connect(str(DEFAULT_EQUITY_DB), timeout=10) as conn:
            where = ["1=1"]
            params = []
            if sym != "ALL" and sym != "BANKNIFTY":
                where.append("symbol = ?")
                params.append(sym)
            if date_from:
                where.append("substr(ts_ist, 1, 10) >= ?")
                params.append(date_from)
            if date_to:
                where.append("substr(ts_ist, 1, 10) <= ?")
                params.append(date_to)

            if category == "equity_resampled" and timeframe == "1d":
                params.append(lim)
                rows = conn.execute(
                    f"""
                    SELECT substr(ts_ist,1,10) AS d, symbol,
                           MIN(open) AS o_approx, MAX(high) AS h, MIN(low) AS l,
                           AVG(close) AS avg_c, SUM(volume) AS vol, COUNT(*) AS bars
                    FROM equity_candles_1m
                    WHERE {' AND '.join(where)}
                    GROUP BY d, symbol
                    ORDER BY d DESC, symbol ASC LIMIT ?
                    """,
                    params,
                ).fetchall()
                cols = ["Date (IST)", "Stock (-EQ)", "Low", "High", "Avg Close", "Total Volume", "1m Bars"]
                return cols, [[r[0], r[1], round(r[4], 2), round(r[3], 2), round(r[5], 2), int(r[6]), int(r[7])] for r in rows]

            params.append(lim)
            rows = conn.execute(
                f"SELECT ts_ist, symbol, open, high, low, close, volume FROM equity_candles_1m WHERE {' AND '.join(where)} ORDER BY ts_epoch DESC LIMIT ?",
                params,
            ).fetchall()
        cols = ["Timestamp (IST)", "Stock", "Fyers Symbol", "Open", "High", "Low", "Close", "Volume"]
        return cols, [[r[0], r[1], f"NSE:{r[1]}-EQ", round(r[2], 2), round(r[3], 2), round(r[4], 2), round(r[5], 2), int(r[6])] for r in rows]

    # 6. rl DB
    if db_key == "rl" and category == "rl_runs":
        qs = RLTrainingRun.objects.using("rl").order_by("-started_at")
        rows = list(qs[:lim])
        cols = ["Run ID", "Algorithm", "Symbol", "TF", "Mode", "Feature Set", "Status", "Val Return %", "Started (IST)"]
        data = []
        for r in rows:
            m = r.metrics or {}
            if sym != "ALL" and m.get("symbol") != sym:
                continue
            val_ret = (m.get("validation") or {}).get("portfolio_return_pct")
            data.append([
                r.run_id, r.algorithm, m.get("symbol", "—"), m.get("timeframe", "—"),
                m.get("mode", "—"), m.get("feature_set", "full"), r.status,
                round(float(val_ret), 3) if val_ret is not None else "—", _fmt_dt(r.started_at),
            ])
        return cols, data

    if db_key == "rl":
        qs = RLPrediction.objects.using("rl").select_related("outcome").order_by("-observed_at")
        if sym != "ALL":
            qs = qs.filter(instrument=sym)
        if timeframe in ("5m", "15m", "1h", "1d"):
            qs = qs.filter(timeframe=timeframe)
        rows = list(qs[:lim])
        cols = ["Candle (IST)", "Symbol", "TF", "Mode", "Direction", "Ref Price", "Next Close", "Move %", "Net Trade %", "Model"]
        data = []
        for r in rows:
            o = getattr(r, "outcome", None)
            data.append([
                _fmt_dt(r.observed_at), r.instrument, r.timeframe, r.mode, r.direction,
                round(float(r.reference_price), 2),
                round(float(o.actual_price), 2) if o else "—",
                round(float(o.actual_return_pct), 3) if o else "—",
                round(float(o.reward or 0.0), 3) if o else "—",
                r.model_version,
            ])
        return cols, data

    # 7. backtest DB
    if db_key == "backtest":
        runs = list_backtest_runs(limit=lim)
        if sym != "ALL":
            runs = [r for r in runs if r["symbol"] in (sym, "ALL")]
        cols = ["Run ID", "Created", "Run Name", "Category", "Strategy", "Symbol", "TF", "Horizon", "Cost %", "Trades", "WR %", "Gross %", "Net %", "Net INR"]
        data = [[r["id"], r["created_at"], r["run_name"], r["category"], r["strategy"], r["symbol"], r["timeframe"], r["horizon"], r["round_trip_cost_pct"], r["total_trades"], r["win_rate_pct"], r["gross_pnl_pct"], r["net_pnl_pct"], r["net_pnl_inr"]] for r in runs]
        return cols, data

    # 8. advanced_paper_portfolio.sqlite3
    if db_key == "paper_portfolio_sqlite":
        if not PAPER_PORTFOLIO_DB.exists():
            return ["Info"], [["Paper portfolio DB not found."]]
        with sqlite3.connect(str(PAPER_PORTFOLIO_DB), timeout=10) as conn:
            if category == "straddle_decay":
                q = "SELECT trade_date, symbol, expiry_date, pair_type, pair_label, start_combined, end_combined, decay_pts, decay_pct, gross_profit_inr FROM straddle_daily_decay"
                p = []
                if sym != "ALL":
                    q += " WHERE symbol = ?"
                    p.append(sym)
                q += " ORDER BY trade_date DESC, symbol ASC LIMIT ?"
                p.append(lim)
                rows = conn.execute(q, p).fetchall()
                cols = ["Date", "Symbol", "Expiry", "Type", "Pair", "Start ₹", "End ₹", "Decay Pts", "Decay %", "Gross Profit ₹"]
                return cols, [list(r) for r in rows]
            if category == "paper_pnl_log":
                rows = conn.execute(
                    "SELECT ts_ist, total_pnl_inr, total_pnl_pct, equity_pnl_inr, futures_pnl_inr, options_pnl_inr, open_count FROM paper_pnl_snapshots ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
                cols = ["Time (IST)", "Total P&L ₹", "Total P&L %", "Equity ₹", "Futures ₹", "Options ₹", "Open Pos"]
                return cols, [list(r) for r in rows]
            rows = conn.execute(
                "SELECT id, status, segment, product_type, underlying, contract_symbol, side, qty, avg_entry_price, last_ltp, net_pnl_inr, pnl_pct, opened_at FROM paper_positions ORDER BY id DESC LIMIT ?",
                (lim,),
            ).fetchall()
            cols = ["ID", "Status", "Segment", "Product", "Underlying", "Contract", "Side", "Qty", "Entry ₹", "LTP ₹", "P&L ₹", "P&L %", "Opened"]
            return cols, [list(r) for r in rows]

    # 9. v2_adaptive_brain.sqlite3
    if db_key == "adaptive_brain_sqlite":
        diag = get_adaptive_brain_diagnostics(timeframe="1h")
        if category == "mtf_matrix":
            mtf = diag.get("mtf_accuracy") or {}
            cols = ["Scrip", "Best TF", "5m Net %", "15m Net %", "1h Net %", "1d Net %"]
            data = []
            for r in mtf.get("rows") or []:
                if sym != "ALL" and r["symbol"] != sym:
                    continue
                tfs = r.get("timeframes") or {}
                data.append([
                    r["symbol"], r["best_timeframe"],
                    tfs.get("5m", {}).get("net_pct", "—"),
                    tfs.get("15m", {}).get("net_pct", "—"),
                    tfs.get("1h", {}).get("net_pct", "—"),
                    tfs.get("1d", {}).get("net_pct", "—"),
                ])
            return cols, data
        feats = diag.get("features") or []
        cols = ["Feature", "Group", "Learned Weight", "Share %", "Rolling IC", "Learned Role"]
        return cols, [[f["label"], f["group"], f["weight"], f["importance_pct"], f["rolling_ic"], f["learned_role"]] for f in feats]

    return ["Info"], [["Select a valid database & category."]]


@never_cache
def data_centre_dashboard(request):
    """Render the Unified ISOQUANT Data Centre (`/data-centre/`)."""
    import json
    return render(
        request,
        "chain/data_centre.html",
        {
            "supported_symbols": list(ALLOWED_SYMBOLS),
            "catalog_json": json.dumps(DATA_CENTRE_CATALOG),
        },
    )


@require_GET
@never_cache
def data_centre_health_api(request):
    return JsonResponse({"status": "ok", "databases": _get_all_database_health()})


@require_GET
@never_cache
def data_centre_query_api(request):
    try:
        cols, rows = query_data_centre(
            db_key=request.GET.get("db", "prediction").strip(),
            category=request.GET.get("category", "futures_agg").strip(),
            symbol=request.GET.get("symbol", "BANKNIFTY").upper().strip(),
            timeframe=request.GET.get("timeframe", "1h").strip(),
            date_from=request.GET.get("date_from", "").strip(),
            date_to=request.GET.get("date_to", "").strip(),
            limit=int(request.GET.get("limit", "150")),
        )
        return JsonResponse({"status": "ok", "columns": cols, "rows": rows, "row_count": len(rows)})
    except ValueError as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    except Exception:
        logger.exception("Data Centre query failed")
        return JsonResponse({"status": "error", "error": "Data query failed. Check server log."}, status=500)


@require_GET
@never_cache
def data_centre_export_csv_api(request):
    try:
        db_key = request.GET.get("db", "prediction").strip()
        cat = request.GET.get("category", "futures_agg").strip()
        cols, rows = query_data_centre(
            db_key=db_key,
            category=cat,
            symbol=request.GET.get("symbol", "BANKNIFTY").upper().strip(),
            timeframe=request.GET.get("timeframe", "1h").strip(),
            date_from=request.GET.get("date_from", "").strip(),
            date_to=request.GET.get("date_to", "").strip(),
            limit=int(request.GET.get("limit", "1000")),
        )
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        w.writerows(rows)
        resp = HttpResponse(buf.getvalue(), content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="isoquant_datacentre_{db_key}_{cat}.csv"'
        return resp
    except Exception as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
