#!/usr/bin/env python3
"""Safe, batched SQLite -> Django/PostgreSQL futures history importer.

Default mode is a source-only dry run. Pass --apply to write to PostgreSQL.
Never writes to the source SQLite databases or webapp/db.sqlite3.
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = PROJECT_ROOT / "webapp"
sys.path.insert(0, str(WEBAPP_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "isoquant_django.settings")

TARGETS = (
    "BANKNIFTY", "SBIN", "PNB", "KOTAKBANK", "INDUSINDBK",
    "IDFCFIRSTB", "ICICIBANK", "HDFCBANK", "FEDERALBNK",
    "CANBK", "BANKBARODA", "AXISBANK",
)
SOURCES = (
    {
        "path": Path.home() / "trading_project/futures_project/database/futures.db",
        "table": "futures_data",
        "kind": "index",
        "symbol_column": "symbol",
        "select": "symbol, contract, expiry, datetime, open, high, low, close, volume, open_interest",
        "where": "(symbol IN (?) OR symbol LIKE ?)",
        "params": ("BANKNIFTY", "NSE:BANKNIFTY%"),
    },
    {
        "path": Path.home() / "trading_project/futures_project/fno_stocks_project/database/fno_stocks.db",
        "table": "fno_stocks_data",
        "kind": "stocks",
        "symbol_column": "stock",
        "select": "stock, symbol, contract, expiry, datetime, open, high, low, close, volume, open_interest",
        "where": "stock IN (" + ",".join("?" for _ in TARGETS[1:]) + ")",
        "params": TARGETS[1:],
    },
)

def parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp missing")
    dt = datetime.fromisoformat(value.strip())
    if dt.tzinfo is None:
        # Source timestamps are normally ISO strings with +05:30. Treat naive values as India time.
        from zoneinfo import ZoneInfo
        dt = dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
    return dt

def parse_expiry(value: Any) -> date:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expiry missing")
    return date.fromisoformat(value.strip()[:10])

def parse_decimal(value: Any, field: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field} missing")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not numeric") from None
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result

def parse_integer(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative integer or NULL")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not numeric") from None
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(f"{field} must be a finite non-negative integer")
    return int(number)

def normalize_row(source: dict[str, Any], row: sqlite3.Row) -> dict[str, Any]:
    underlying = "BANKNIFTY" if source["kind"] == "index" else str(row["stock"]).strip().upper()
    provider_symbol = str(row["symbol"]).strip().upper()
    if not provider_symbol:
        raise ValueError("provider symbol missing")
    expiry = parse_expiry(row["expiry"])
    timestamp = parse_timestamp(row["datetime"])
    o = parse_decimal(row["open"], "open")
    h = parse_decimal(row["high"], "high")
    lo = parse_decimal(row["low"], "low")
    c = parse_decimal(row["close"], "close")
    if h < max(o, lo, c):
        raise ValueError("high is below open, low, or close")
    if lo > min(o, h, c):
        raise ValueError("low is above open, high, or close")
    volume = parse_integer(row["volume"], "volume")
    oi = parse_integer(row["open_interest"], "open_interest")
    return {
        "underlying": underlying,
        "provider_symbol": provider_symbol,
        "expiry": expiry,
        "timestamp": timestamp,
        "open_price": o,
        "high_price": h,
        "low_price": lo,
        "close_price": c,
        "volume": volume,
        "open_interest": oi,
    }

def iter_source_rows(source: dict[str, Any], batch_size: int) -> Iterator[sqlite3.Row]:
    path = source["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Source database not found: {path}")
    uri = f"file:{path.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (source["table"],),
        ).fetchone()
        if not exists:
            raise RuntimeError(f"Table {source['table']} not found in {path}")
        query = (
            f"SELECT {source['select']} FROM {source['table']} "
            f"WHERE {source['where']} ORDER BY {source['symbol_column']}, symbol, expiry, datetime"
        )
        cursor = connection.execute(query, source["params"])
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for row in rows:
                yield row
    finally:
        connection.close()

def main() -> int:
    parser = argparse.ArgumentParser(description="Import local futures history into PostgreSQL.")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--apply", action="store_true", help="write valid records to PostgreSQL (default: dry-run)")
    parser.add_argument("--max-errors", type=int, default=30, help="maximum row errors printed")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    # In dry-run, only inspect source SQLite files. No Django DB connection is needed.
    if args.apply:
        import django
        django.setup()
        from django.db import transaction
        from django.utils import timezone
        from chain.persistence_models import DataUpdateRun, HistoricalCandle, MarketInstrument

    print("FUTURES SQLITE -> POSTGRESQL", "APPLY MODE" if args.apply else "DRY-RUN MODE")
    print("Source SQLite files are opened read-only. Expired contracts are retained.")
    totals = {"seen": 0, "valid": 0, "invalid": 0, "upserted": 0}
    error_messages: list[str] = []
    run = None
    if args.apply:
        run = DataUpdateRun.objects.create(
            dataset="candles", provider="LOCAL_SQLITE", status="running",
            started_at=timezone.now(), details={"sources": [], "batch_size": args.batch_size},
        )

    try:
        # Cache only the small instrument master; candles stream in bounded batches.
        instrument_cache: dict[str, Any] = {}
        if args.apply:
            for inst in MarketInstrument.objects.filter(
                provider="FYERS", exchange="NSE", instrument_type="FUTURE"
            ).only("id", "provider_symbol", "symbol", "expiry_date"):
                instrument_cache[inst.provider_symbol.upper()] = inst

        pending: list[dict[str, Any]] = []
        source_summary = []
        for source in SOURCES:
            source_seen = source_valid = source_invalid = 0
            for row in iter_source_rows(source, args.batch_size):
                totals["seen"] += 1
                source_seen += 1
                try:
                    item = normalize_row(source, row)
                except (ValueError, TypeError, OverflowError) as exc:
                    totals["invalid"] += 1
                    source_invalid += 1
                    if len(error_messages) < args.max_errors:
                        error_messages.append(
                            f"{source['table']} row: {exc}; symbol={row['symbol']!r}; datetime={row['datetime']!r}"
                        )
                    continue
                totals["valid"] += 1
                source_valid += 1
                if args.apply:
                    symbol = item["provider_symbol"]
                    inst = instrument_cache.get(symbol)
                    if inst is None:
                        inst = MarketInstrument.objects.create(
                            symbol=item["underlying"],
                            exchange="NSE",
                            instrument_type="FUTURE",
                            provider="FYERS",
                            provider_symbol=symbol,
                            underlying_symbol=item["underlying"],
                            expiry_date=item["expiry"],
                            is_active=False,
                            metadata_verified=False,
                            metadata_source="local SQLite futures history import",
                        )
                        instrument_cache[symbol] = inst
                    pending.append({
                        "instrument_id": inst.pk,
                        "timeframe": "1m",
                        "timestamp": item["timestamp"],
                        "open_price": item["open_price"],
                        "high_price": item["high_price"],
                        "low_price": item["low_price"],
                        "close_price": item["close_price"],
                        "volume": item["volume"],
                        "open_interest": item["open_interest"],
                        "source": "LOCAL_SQLITE",
                    })
                    if len(pending) >= args.batch_size:
                        with transaction.atomic():
                            objects = [HistoricalCandle(**x) for x in pending]
                            HistoricalCandle.objects.bulk_create(
                                objects,
                                batch_size=args.batch_size,
                                update_conflicts=True,
                                update_fields=[
                                    "open_price", "high_price", "low_price", "close_price",
                                    "volume", "open_interest", "source",
                                ],
                                unique_fields=["instrument", "timeframe", "timestamp"],
                            )
                        totals["upserted"] += len(pending)
                        pending.clear()
            source_summary.append({
                "table": source["table"], "rows_seen": source_seen,
                "valid": source_valid, "invalid": source_invalid,
            })
            print(f"{source['table']}: scanned={source_seen:,}, valid={source_valid:,}, skipped={source_invalid:,}")

        if args.apply and pending:
            with transaction.atomic():
                objects = [HistoricalCandle(**x) for x in pending]
                HistoricalCandle.objects.bulk_create(
                    objects,
                    batch_size=args.batch_size,
                    update_conflicts=True,
                    update_fields=[
                        "open_price", "high_price", "low_price", "close_price",
                        "volume", "open_interest", "source",
                    ],
                    unique_fields=["instrument", "timeframe", "timestamp"],
                )
            totals["upserted"] += len(pending)
            pending.clear()

        if args.apply:
            run.status = "partial" if totals["invalid"] else "success"
            run.finished_at = timezone.now()
            run.records_seen = min(totals["seen"], 2_147_483_647)
            run.records_inserted = min(totals["upserted"], 2_147_483_647)
            run.records_updated = 0  # bulk upsert does not distinguish inserts from conflict updates
            run.records_skipped = min(totals["invalid"], 2_147_483_647)
            run.details = {
                "sources": source_summary, "batch_size": args.batch_size,
                "upserted_rows": totals["upserted"],
                "note": "records_inserted stores rows submitted to PostgreSQL upsert; insert/update split is not available from bulk upsert.",
                "sample_errors": error_messages,
            }
            run.save(update_fields=[
                "status", "finished_at", "records_seen", "records_inserted",
                "records_updated", "records_skipped", "details",
            ])
    except Exception as exc:
        if args.apply and run is not None:
            run.status = "failed"
            run.finished_at = timezone.now()
            run.error_message = f"{type(exc).__name__}: {exc}"[:10000]
            run.details = {"sample_errors": error_messages, "totals": totals}
            run.save(update_fields=["status", "finished_at", "error_message", "details"])
        raise

    print("=" * 72)
    print(f"Rows scanned: {totals['seen']:,}")
    print(f"Valid rows:   {totals['valid']:,}")
    print(f"Skipped rows: {totals['invalid']:,}")
    if args.apply:
        print(f"Rows upserted: {totals['upserted']:,}")
        print(f"Audit run ID: {run.pk} ({run.status})")
    else:
        print("PostgreSQL writes: 0")
        print("To write, review this report and rerun with --apply.")
    if error_messages:
        print("Sample validation errors:")
        for message in error_messages:
            print(" - " + message)
    if totals["invalid"]:
        print("Review skipped rows before treating the dataset as fully clean.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
