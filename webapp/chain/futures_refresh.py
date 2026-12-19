"""Read-only Fyers refresh service for the futures dashboard.

This module fetches market data only.  It deliberately has no broker-order
methods and keeps all dashboard updates in the existing default database.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
import os
import time
from zoneinfo import ZoneInfo

from django.db import transaction
from django.utils import timezone

from isoquant.fyers_candle_adapter import adapt_fyers_candles

from .fyers_client import DataSourceError, FyersReadOnlyClient
from .persistence_models import DataUpdateRun, HistoricalCandle, MarketInstrument


IST = ZoneInfo("Asia/Kolkata")
TARGET_UNDERLYINGS = (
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
CONTRACTS_PER_UNDERLYING = 3
SESSION_OPEN = (9, 15)
SESSION_CLOSE = (15, 40)


def current_futures_by_underlying(today=None) -> dict[str, list[MarketInstrument]]:
    """Return up to three current contracts for every supported underlying.

    Expired contracts remain in the database for historical analysis; they are
    intentionally excluded from both this refresh and the Futures dashboard.
    """
    today = today or timezone.now().astimezone(IST).date()
    contracts = (
        MarketInstrument.objects.filter(
            instrument_type="FUTURE",
            provider="FYERS",
            exchange="NSE",
            underlying_symbol__in=TARGET_UNDERLYINGS,
            expiry_date__gte=today,
        )
        .order_by("underlying_symbol", "expiry_date", "pk")
    )
    selected: dict[str, list[MarketInstrument]] = defaultdict(list)
    for contract in contracts:
        bucket = selected[contract.underlying_symbol]
        if len(bucket) < CONTRACTS_PER_UNDERLYING:
            bucket.append(contract)
    return selected


def _regular_completed_candle(record: dict) -> bool:
    """Keep completed minute candles within normal NSE session hours only."""
    timestamp = record["timestamp"].astimezone(IST)
    now = timezone.now().astimezone(IST)
    minute = timestamp.hour * 60 + timestamp.minute
    opening = SESSION_OPEN[0] * 60 + SESSION_OPEN[1]
    closing = SESSION_CLOSE[0] * 60 + SESSION_CLOSE[1]
    return opening <= minute < closing and timestamp + timedelta(minutes=1) <= now


def _refresh_start_date(instrument: MarketInstrument) -> str:
    """Use a small overlap without making an unbounded historical request."""
    now_ist = timezone.now().astimezone(IST)
    latest = (
        HistoricalCandle.objects.filter(instrument=instrument, timeframe="1m")
        .order_by("-timestamp")
        .values_list("timestamp", flat=True)
        .first()
    )
    fallback = now_ist.date() - timedelta(days=7)
    if latest is None:
        return fallback.isoformat()
    return max(fallback, latest.astimezone(IST).date() - timedelta(days=1)).isoformat()


def _upsert_latest_candles(
    instrument: MarketInstrument, records: list[dict]
) -> tuple[int, int]:
    """Insert candles and preserve stored OI when incoming OI is missing."""
    if not records:
        return 0, 0

    timestamps = [record["timestamp"] for record in records]

    existing = {
        timestamp: (pk, open_interest)
        for timestamp, pk, open_interest in HistoricalCandle.objects.filter(
            instrument=instrument,
            timeframe="1m",
            timestamp__in=timestamps,
        ).values_list("timestamp", "pk", "open_interest")
    }

    creates = []
    updates = []

    for record in records:
        existing_row = existing.get(record["timestamp"])
        incoming_oi = record.get("open_interest")

        values = {
            "open_price": record["open_price"],
            "high_price": record["high_price"],
            "low_price": record["low_price"],
            "close_price": record["close_price"],
            "volume": record["volume"],
            "open_interest": incoming_oi,
            "source": "FYERS",
        }

        if existing_row is not None:
            existing_pk, existing_oi = existing_row

            if incoming_oi is None:
                values["open_interest"] = existing_oi

            updates.append(
                HistoricalCandle(
                    pk=existing_pk,
                    instrument=instrument,
                    timeframe="1m",
                    timestamp=record["timestamp"],
                    **values,
                )
            )
        else:
            creates.append(
                HistoricalCandle(
                    instrument=instrument,
                    timeframe="1m",
                    timestamp=record["timestamp"],
                    **values,
                )
            )

    with transaction.atomic():
        if creates:
            HistoricalCandle.objects.bulk_create(creates, batch_size=500)

        if updates:
            HistoricalCandle.objects.bulk_update(
                updates,
                [
                    "open_price",
                    "high_price",
                    "low_price",
                    "close_price",
                    "volume",
                    "open_interest",
                    "source",
                ],
                batch_size=500,
            )

    return len(creates), len(updates)


def _refresh_contract(client: FyersReadOnlyClient, instrument: MarketInstrument) -> dict:
    started = timezone.now()
    run = DataUpdateRun.objects.create(
        dataset="candles",
        provider="FYERS",
        status="running",
        started_at=started,
        details={
            "instrument_id": instrument.pk,
            "underlying_symbol": instrument.underlying_symbol,
            "provider_symbol": instrument.provider_symbol,
            "mode": "futures_dashboard_latest_upsert",
        },
    )
    common = {
        "contract_symbol": instrument.provider_symbol,
        "expiry": instrument.expiry_date.isoformat() if instrument.expiry_date else None,
    }
    try:
        if not instrument.provider_symbol:
            raise DataSourceError("Missing Fyers provider symbol.")
        response = client.history(
            symbol=instrument.provider_symbol,
            resolution="1",
            range_from=_refresh_start_date(instrument),
            range_to=timezone.now().astimezone(IST).date().isoformat(),
            date_format="1",
            # A specific current contract must not be silently rolled over.
            cont_flag="0",
        )
        raw_candles = response.get("candles", [])
        rejected_candles = []

        records = adapt_fyers_candles(
            response,
            provider_symbol=instrument.provider_symbol,
            timeframe="1m",
            skip_invalid_candles=True,
            rejected_candles=rejected_candles,
        )

        records_before_session_filter = len(records)
        records = [
            record
            for record in records
            if _regular_completed_candle(record)
        ]
        session_filtered = records_before_session_filter - len(records)
        inserted, updated = _upsert_latest_candles(instrument, records)
        latest = (
            HistoricalCandle.objects.filter(instrument=instrument, timeframe="1m")
            .order_by("-timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        run.status = "success"
        run.records_seen = len(raw_candles)
        run.records_inserted = inserted
        run.records_updated = updated
        run.records_skipped = len(raw_candles) - len(records)
        run.finished_at = timezone.now()
        run.details = {
            **run.details,
            "eligible_candles": len(records),
            "invalid_candles_rejected": len(rejected_candles),
            "invalid_candle_examples": rejected_candles[:20],
            "session_filtered_candles": session_filtered,
            "latest_stored_timestamp": latest.isoformat() if latest else None,
        }
        run.save(update_fields=[
            "status", "records_seen", "records_inserted", "records_updated",
            "records_skipped", "finished_at", "details",
        ])
        return {
            **common,
            "status": "success",
            "source": "FYERS",
            "received": len(raw_candles),
            "eligible": len(records),
            "inserted": inserted,
            "updated": updated,
            "filtered": len(raw_candles) - len(records),
            "latest_stored_timestamp": latest.isoformat() if latest else None,
        }
    except Exception as exc:  # Provider failures are reported per contract.
        detail = f"{type(exc).__name__}: {str(exc)[:300]}"
        run.status = "failed"
        run.finished_at = timezone.now()
        run.error_message = detail
        run.save(update_fields=["status", "finished_at", "error_message"])
        return {
            **common,
            "status": "failed",
            "source": "FYERS",
            "error": detail,
            "inserted": 0,
            "updated": 0,
        }


def _refresh_contract_paced(client, instrument):
    """Pace sequential Fyers history requests to avoid bursts."""
    try:
        delay = max(
            0.0,
            float(os.environ.get("FUTURES_REFRESH_REQUEST_DELAY_SECONDS", "1.0")),
        )
    except (TypeError, ValueError):
        delay = 1.0

    if delay:
        time.sleep(delay)

    return _refresh_contract(client, instrument)


def refresh_current_futures() -> dict:
    """Refresh the current three futures contracts for each target underlying."""
    selected = current_futures_by_underlying()
    client = FyersReadOnlyClient()
    availability_error = None
    try:
        if not client.available:
            raise DataSourceError(client.status.reason)
        client.profile()
    except Exception as exc:  # One credential/session failure, 12 visible outcomes.
        availability_error = f"{type(exc).__name__}: {str(exc)[:300]}"

    results = []
    for symbol in TARGET_UNDERLYINGS:
        instruments = selected.get(symbol, [])
        if not instruments:
            results.append({
                "underlying": symbol,
                "status": "skipped",
                "source": "NONE",
                "reason": "No registered non-expired futures contract.",
                "contracts": [],
            })
            continue
        contracts = (
            [{
                "contract_symbol": instrument.provider_symbol,
                "expiry": instrument.expiry_date.isoformat() if instrument.expiry_date else None,
                "status": "failed",
                "source": "FYERS",
                "error": availability_error,
                "inserted": 0,
                "updated": 0,
            } for instrument in instruments]
            if availability_error
            else [_refresh_contract_paced(client, instrument) for instrument in instruments]
        )
        failures = sum(item["status"] == "failed" for item in contracts)
        successes = sum(item["status"] == "success" for item in contracts)
        results.append({
            "underlying": symbol,
            "status": "success" if failures == 0 else "partial" if successes else "failed",
            "source": "FYERS",
            "contracts": contracts,
            "inserted": sum(item.get("inserted", 0) for item in contracts),
            "updated": sum(item.get("updated", 0) for item in contracts),
        })

    succeeded = sum(result["status"] == "success" for result in results)
    failed = sum(result["status"] == "failed" for result in results)
    partial = sum(result["status"] == "partial" for result in results)
    return {
        "status": (
            "success" if not failed and not partial
            else "partial" if succeeded or partial
            else "failed"
        ),
        "data_source": "FYERS",
        "refresh_scope": "current non-expired futures only; maximum three expiries per underlying",
        "observed_at": timezone.now().astimezone(IST).isoformat(),
        "total_underlyings": len(TARGET_UNDERLYINGS),
        "succeeded": succeeded,
        "partial": partial,
        "failed": failed,
        "skipped": sum(result["status"] == "skipped" for result in results),
        "inserted": sum(result.get("inserted", 0) for result in results),
        "updated": sum(result.get("updated", 0) for result in results),
        "results": results,
    }
