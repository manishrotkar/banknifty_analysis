#!/usr/bin/env python3
"""Read-only dry-run audit for importing selected futures history into PostgreSQL.

This script intentionally does not connect to PostgreSQL and never writes to either
source SQLite database. It audits source coverage and data quality only.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

TARGETS = (
    "BANKNIFTY",
    "SBIN",
    "PNB",
    "KOTAKBANK",
    "INDUSINDBK",
    "IDFCFIRSTB",
    "ICICIBANK",
    "HDFCBANK",
    "FEDERALBNK",
    "CANBK",
    "BANKBARODA",
    "AXISBANK",
)

ROOT = Path.home() / "trading_project"
SOURCES = (
    {
        "path": ROOT / "futures_project" / "database" / "futures.db",
        "table": "futures_data",
        "kind": "index",
        "symbol_column": "symbol",
        "select": (
            "symbol, contract, expiry, datetime, "
            "open, high, low, close, volume, open_interest"
        ),
        "key_columns": ("symbol", "contract", "datetime"),
    },
    {
        "path": ROOT / "futures_project" / "fno_stocks_project" / "database" / "fno_stocks.db",
        "table": "fno_stocks_data",
        "kind": "stocks",
        "symbol_column": "stock",
        "select": (
            "stock, symbol, contract, expiry, datetime, "
            "open, high, low, close, volume, open_interest"
        ),
        "key_columns": ("stock", "symbol", "expiry", "datetime"),
    },
)

BATCH_SIZE = 10_000


def parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp is empty or not text")
    return datetime.fromisoformat(value.strip())


def parse_expiry(value: Any) -> date:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expiry is empty or not text")
    return date.fromisoformat(value.strip()[:10])


def numeric_price(value: Any, field: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field} is missing")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} is not numeric") from None
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def nonnegative_integer(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative integer or NULL")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} is not numeric") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    if not number.is_integer():
        raise ValueError(f"{field} is fractional ({value!r})")
    return int(number)


def source_uri(path: Path) -> str:
    # URI mode=ro makes SQLite reject writes through this connection.
    return f"file:{path.as_posix()}?mode=ro"


def get_targets(source: dict[str, Any]) -> tuple[str, ...]:
    return ("BANKNIFTY",) if source["kind"] == "index" else tuple(
        symbol for symbol in TARGETS if symbol != "BANKNIFTY"
    )


def make_query(source: dict[str, Any]) -> str:
    table = source["table"]
    symbol_column = source["symbol_column"]
    selected = source["select"]
    targets = get_targets(source)
    placeholders = ",".join("?" for _ in targets)
    if source["kind"] == "index":
        # Source symbol values use forms such as NSE:BANKNIFTY26OCTFUT.
        clauses = [f"{symbol_column} = ?"]
        params_sql = [f"{symbol_column} LIKE ?"]
        where = f"({symbol_column} IN ({placeholders}) OR {symbol_column} LIKE ?)"
        # The prefix filter is constrained to the configured underlying.
        return (
            f"SELECT {selected} FROM {table} WHERE {where} "
            f"ORDER BY {symbol_column}, contract, expiry, datetime"
        )
    # Stock table has a separate underlying column, which is the reliable filter.
    return (
        f"SELECT {selected} FROM {table} "
        f"WHERE {symbol_column} IN ({placeholders}) "
        f"ORDER BY {symbol_column}, symbol, expiry, datetime"
    )


def query_params(source: dict[str, Any]) -> tuple[Any, ...]:
    targets = get_targets(source)
    if source["kind"] == "index":
        return (*targets, "NSE:BANKNIFTY%")
    return targets


def row_identity(source: dict[str, Any], row: sqlite3.Row) -> tuple[Any, ...]:
    return tuple(row[column] for column in source["key_columns"])


def audit_source(source: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    path = source["path"]
    report: dict[str, Any] = {
        "path": str(path),
        "table": source["table"],
        "contracts": {},
        "rows_seen": 0,
        "eligible_rows": 0,
        "invalid_rows": 0,
        "duplicate_keys": 0,
        "errors": [],
        "missing_targets": [],
    }

    if not path.is_file():
        report["errors"].append(f"Source database not found: {path}")
        return report, False

    connection: sqlite3.Connection | None = None
    seen_keys: set[tuple[Any, ...]] = set()
    found_targets: set[str] = set()
    target_column = source["symbol_column"]

    try:
        connection = sqlite3.connect(source_uri(path), uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        table_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (source["table"],),
        ).fetchone()
        if not table_exists:
            report["errors"].append(f"Table {source['table']} does not exist")
            return report, False

        query = make_query(source)
        cursor = connection.execute(query, query_params(source))

        while True:
            batch = cursor.fetchmany(BATCH_SIZE)
            if not batch:
                break

            for row in batch:
                report["rows_seen"] += 1
                raw_symbol = str(row[target_column]).strip().upper()
                underlying = "BANKNIFTY" if source["kind"] == "index" else raw_symbol
                found_targets.add(underlying)

                contract_symbol = (
                    row["symbol"] if source["kind"] == "stocks" else row["symbol"]
                )
                contract = str(row["contract"]).strip()
                expiry_text = str(row["expiry"]).strip()
                timestamp_text = str(row["datetime"]).strip()
                contract_key = (underlying, str(contract_symbol), expiry_text)
                entry = report["contracts"].setdefault(
                    contract_key,
                    {
                        "underlying": underlying,
                        "provider_symbol": str(contract_symbol),
                        "contract": contract,
                        "expiry": expiry_text,
                        "rows": 0,
                        "eligible": 0,
                        "invalid": 0,
                        "first_timestamp": None,
                        "last_timestamp": None,
                    },
                )
                entry["rows"] += 1

                key = row_identity(source, row)
                if key in seen_keys:
                    report["duplicate_keys"] += 1
                    entry["invalid"] += 1
                    report["invalid_rows"] += 1
                    report["errors"].append(
                        f"Duplicate source key in {source['table']}: {key!r}"
                    )
                    continue
                seen_keys.add(key)

                problems: list[str] = []
                try:
                    timestamp = parse_timestamp(timestamp_text)
                except ValueError as exc:
                    timestamp = None
                    problems.append(str(exc))

                try:
                    expiry = parse_expiry(expiry_text)
                except ValueError as exc:
                    expiry = None
                    problems.append(str(exc))

                prices: dict[str, float] = {}
                for field in ("open", "high", "low", "close"):
                    try:
                        prices[field] = numeric_price(row[field], field)
                    except ValueError as exc:
                        problems.append(str(exc))

                if len(prices) == 4:
                    if prices["high"] < max(prices["open"], prices["low"], prices["close"]):
                        problems.append("high is below open, low, or close")
                    if prices["low"] > min(prices["open"], prices["high"], prices["close"]):
                        problems.append("low is above open, high, or close")

                for field in ("volume", "open_interest"):
                    try:
                        nonnegative_integer(row[field], field)
                    except ValueError as exc:
                        problems.append(str(exc))

                if problems:
                    report["invalid_rows"] += 1
                    entry["invalid"] += 1
                    if len(report["errors"]) < 100:
                        report["errors"].append(
                            f"{source['table']} row key={key!r}: "
                            + "; ".join(problems)
                        )
                    continue

                report["eligible_rows"] += 1
                entry["eligible"] += 1
                stamp = timestamp.isoformat()
                if entry["first_timestamp"] is None or stamp < entry["first_timestamp"]:
                    entry["first_timestamp"] = stamp
                if entry["last_timestamp"] is None or stamp > entry["last_timestamp"]:
                    entry["last_timestamp"] = stamp

        report["missing_targets"] = sorted(set(get_targets(source)) - found_targets)

    except sqlite3.Error as exc:
        report["errors"].append(f"SQLite error: {exc}")
        return report, False
    finally:
        if connection is not None:
            connection.close()

    return report, not report["errors"] and report["invalid_rows"] == 0


def print_report(report: dict[str, Any]) -> None:
    print(f"\n{'=' * 88}")
    print(f"SOURCE: {report['table']}")
    print(f"Path: {report['path']}")
    print(f"Rows scanned: {report['rows_seen']:,}")
    print(f"Eligible rows: {report['eligible_rows']:,}")
    print(f"Invalid rows: {report['invalid_rows']:,}")
    print(f"Duplicate source keys: {report['duplicate_keys']:,}")
    print(f"Contracts found: {len(report['contracts']):,}")
    print("-" * 88)

    ordered = sorted(
        report["contracts"].values(),
        key=lambda item: (
            item["underlying"],
            item["expiry"],
            item["provider_symbol"],
        ),
    )
    for item in ordered:
        print(
            f"{item['underlying']:12} | {item['provider_symbol']:30.30} | "
            f"expiry={item['expiry']} | rows={item['rows']:>8,} | "
            f"eligible={item['eligible']:>8,} | invalid={item['invalid']:>5,}"
        )
        print(
            f"  first={item['first_timestamp'] or 'N/A'}"
            f" | last={item['last_timestamp'] or 'N/A'}"
        )

    if report["missing_targets"]:
        print("Targets with no rows: " + ", ".join(report["missing_targets"]))
    if report["errors"]:
        print("\nProblems (up to 100 shown):")
        for error in report["errors"][:100]:
            print(f"  - {error}")
        if len(report["errors"]) > 100:
            print(f"  ... and {len(report['errors']) - 100} more problem messages")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only dry-run audit of selected SQLite futures history."
    )
    global BATCH_SIZE
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Rows fetched per batch (default: {BATCH_SIZE})",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    # Keep the query memory bounded by batches. Duplicate detection is in-memory
    # for the selected subset only; report the subset's scale for visibility.
    BATCH_SIZE = args.batch_size

    print("FUTURES HISTORY IMPORT AUDIT — READ-ONLY DRY RUN")
    print("No PostgreSQL connection or database writes will be performed.")
    print("Configured targets: " + ", ".join(TARGETS))

    reports: list[dict[str, Any]] = []
    all_ok = True
    for source in SOURCES:
        report, ok = audit_source(source)
        reports.append(report)
        print_report(report)
        all_ok = all_ok and ok

    total_seen = sum(report["rows_seen"] for report in reports)
    total_eligible = sum(report["eligible_rows"] for report in reports)
    total_invalid = sum(report["invalid_rows"] for report in reports)

    print(f"\n{'=' * 88}")
    print("FINAL SUMMARY")
    print(f"Rows scanned:   {total_seen:,}")
    print(f"Eligible rows:  {total_eligible:,}")
    print(f"Invalid rows:   {total_invalid:,}")
    print(f"Source errors:  {sum(len(r['errors']) > 0 for r in reports)}")
    print("PostgreSQL writes: 0")
    print("Source SQLite writes: 0")
    if all_ok:
        print("Result: DRY RUN PASSED — review the report before planning an import.")
        return 0
    print("Result: DRY RUN NEEDS REVIEW — do not import until issues are resolved.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
