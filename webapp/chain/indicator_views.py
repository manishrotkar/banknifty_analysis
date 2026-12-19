
"""Technical-indicator APIs and manual Fyers candle refresh."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from django.db import transaction
from django.http import JsonResponse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from isoquant.fyers_candle_adapter import adapt_fyers_candles
from isoquant.candle_persistence import persist_candle_records

from .fyers_client import DataSourceError, FyersReadOnlyClient
from .indicator_calculations import calculate_indicators
from .persistence_models import (
    DataUpdateRun,
    HistoricalCandle,
    MarketInstrument,
)
from .timeframe_aggregation import TIMEFRAME_MINUTES, aggregate_candles


SOURCE = "LOCAL_SQLITE"
MAX_LIMIT = 2000
IST = ZoneInfo("Asia/Kolkata")
SESSION_OPEN = (9, 15)
SESSION_CLOSE = (15, 40)


def _error(message, status=400):
    return JsonResponse({"error": message}, status=status)


def _regular_session_candle(record):
    """Accept only completed candles timestamped within NSE regular hours."""
    timestamp = record["timestamp"].astimezone(IST)
    now = timezone.now().astimezone(IST)

    minute = timestamp.hour * 60 + timestamp.minute
    opening = SESSION_OPEN[0] * 60 + SESSION_OPEN[1]
    closing = SESSION_CLOSE[0] * 60 + SESSION_CLOSE[1]

    return (
        opening <= minute < closing
        and timestamp + timedelta(minutes=1) <= now
    )


@require_GET
def indicator_instruments(request):
    """List non-expired futures contracts that have stored one-minute candles."""
    today = timezone.now().astimezone(IST).date()

    instruments = (
        MarketInstrument.objects.filter(
            instrument_type="FUTURE",
            provider="FYERS",
            exchange="NSE",
            expiry_date__gte=today,
            candles__timeframe="1m",
        )
        .distinct()
        .order_by("underlying_symbol", "expiry_date", "provider_symbol")
    )

    items = [{
        "id": inst.pk,
        "symbol": inst.underlying_symbol or inst.symbol,
        "contract_symbol": inst.provider_symbol,
        "expiry": inst.expiry_date.isoformat() if inst.expiry_date else None,
        "exchange": inst.exchange,
    } for inst in instruments]

    return JsonResponse({
        "count": len(items),
        "symbols": sorted({item["symbol"] for item in items}),
        "instruments": items,
    })

@require_GET
def indicator_candles(request):
    """Return indicators calculated from all stored one-minute sources."""
    raw_id = request.GET.get("instrument_id", "")
    if not raw_id.isdigit():
        return _error("Pass a valid instrument_id.")

    try:
        instrument = MarketInstrument.objects.get(
            pk=int(raw_id), instrument_type="FUTURE"
        )
    except MarketInstrument.DoesNotExist:
        return _error("Futures instrument not found.", 404)

    timeframe = request.GET.get("timeframe", "15m").strip().lower()
    if timeframe not in TIMEFRAME_MINUTES:
        return _error("Unsupported timeframe. Use 1m, 5m, 15m, 1h, or 1d.")

    try:
        limit = int(request.GET.get("limit", "500"))
    except ValueError:
        return _error("limit must be an integer.")
    limit = max(1, min(limit, MAX_LIMIT))

    raw_rows = HistoricalCandle.objects.filter(
        instrument=instrument,
        timeframe="1m",
    ).order_by("timestamp").values(
        "timestamp",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
        "open_interest",
    )

    candles = [{
        "timestamp": row["timestamp"],
        "open": float(row["open_price"]),
        "high": float(row["high_price"]),
        "low": float(row["low_price"]),
        "close": float(row["close_price"]),
        "volume": row["volume"],
        "open_interest": row["open_interest"],
    } for row in raw_rows]

    if not candles:
        return JsonResponse({
            "instrument_id": instrument.pk,
            "timeframe": timeframe,
            "available_bars": 0,
            "returned": 0,
            "candles": [],
        })

    bars = aggregate_candles(candles, timeframe)
    enriched = calculate_indicators(bars)
    output = enriched[-limit:]

    # Multi-timeframe confluence strip (5m / 15m / 1h / 1d) from the same stored 1m candles
    mtf_confluence = []
    for tf_key in ("5m", "15m", "1h", "1d"):
        tf_bars = bars if tf_key == timeframe else aggregate_candles(candles, tf_key)
        tf_enr = enriched if tf_key == timeframe else calculate_indicators(tf_bars[-200:])
        if not tf_enr:
            continue
        last_b = tf_enr[-1]
        st_d = last_b.get("supertrend_direction") or "FLAT"
        e9, e21 = last_b.get("ema9"), last_b.get("ema21")
        ema_bias = "BULL" if (e9 and e21 and e9 > e21) else ("BEAR" if (e9 and e21 and e9 < e21) else "NEUTRAL")
        rsi_v = last_b.get("rsi14")
        adx_v = last_b.get("adx14")
        sig = "BULLISH" if (st_d == "UP" and ema_bias == "BULL") else ("BEARISH" if (st_d == "DOWN" and ema_bias == "BEAR") else "CHOPPY")
        mtf_confluence.append({
            "timeframe": tf_key,
            "supertrend": st_d,
            "ema_bias": ema_bias,
            "rsi14": round(rsi_v, 1) if rsi_v is not None else None,
            "adx14": round(adx_v, 1) if adx_v is not None else None,
            "macd_hist": last_b.get("macd_hist"),
            "signal": sig,
        })

    latest_stored = HistoricalCandle.objects.filter(
        instrument=instrument,
        timeframe="1m",
    ).order_by("-timestamp").values_list("timestamp", flat=True).first()

    return JsonResponse({
        "instrument": {
            "id": instrument.pk,
            "symbol": instrument.underlying_symbol or instrument.symbol,
            "contract_symbol": instrument.provider_symbol,
            "expiry": instrument.expiry_date.isoformat() if instrument.expiry_date else None,
        },
        "timeframe": timeframe,
        "available_bars": len(enriched),
        "returned": len(output),
        "limit": limit,
        "latest_stored_timestamp": latest_stored,
        "mtf_confluence": mtf_confluence,
        "candles": output,
    }, json_dumps_params={"default": str})


@require_POST
def refresh_indicator_candles(request):
    """Manually fetch a recent window from Fyers and insert missing candles."""
    raw_id = request.POST.get("instrument_id", "")
    if not raw_id.isdigit():
        return _error("Pass a valid instrument_id.", 400)

    try:
        instrument = MarketInstrument.objects.get(
            pk=int(raw_id),
            instrument_type="FUTURE",
            provider="FYERS",
            exchange="NSE",
        )
    except MarketInstrument.DoesNotExist:
        return _error("Registered Fyers futures instrument not found.", 404)

    if not instrument.provider_symbol:
        return _error("The selected instrument has no Fyers provider symbol.", 400)

    started = timezone.now()
    run = DataUpdateRun.objects.create(
        dataset="candles",
        provider="FYERS",
        status="running",
        started_at=started,
        details={
            "instrument_id": instrument.pk,
            "provider_symbol": instrument.provider_symbol,
            "mode": "manual_insert_only",
        },
    )

    try:
        client = FyersReadOnlyClient()
        if not client.available:
            raise DataSourceError(client.status.reason)

        client.profile()

        latest = HistoricalCandle.objects.filter(
            instrument=instrument,
            timeframe="1m",
        ).order_by("-timestamp").values_list("timestamp", flat=True).first()

        now_ist = timezone.now().astimezone(IST)
        if latest is not None:
            latest_ist = latest.astimezone(IST)
            # Re-fetch a short overlap to fill gaps; existing timestamps
            # are skipped by the insert-only persistence function.
            start_date = min(
                latest_ist.date() - timedelta(days=1),
                now_ist.date() - timedelta(days=3),
            )
        else:
            start_date = now_ist.date() - timedelta(days=3)

        response = client.history(
            symbol=instrument.provider_symbol,
            resolution="1",
            range_from=start_date.isoformat(),
            range_to=now_ist.date().isoformat(),
            date_format="1",
            cont_flag="1",
        )

        raw_candles = response.get("candles", [])
        records = adapt_fyers_candles(
            response,
            provider_symbol=instrument.provider_symbol,
            timeframe="1m",
        )

        # Exclude outside-session, future, and incomplete minute candles.
        records = [record for record in records if _regular_session_candle(record)]

        # Validate/persist transactionally. Existing timestamps are never updated.
        result = persist_candle_records(
            records,
            provider="FYERS",
            exchange="NSE",
        )

        latest_after = HistoricalCandle.objects.filter(
            instrument=instrument,
            timeframe="1m",
        ).order_by("-timestamp").values_list("timestamp", flat=True).first()

        run.status = "success"
        run.records_seen = len(raw_candles)
        run.records_inserted = result.inserted
        run.records_updated = 0
        run.records_skipped = result.skipped
        run.finished_at = timezone.now()
        run.details = {
            **run.details,
            "eligible_candles": len(records),
            "filtered_candles": len(raw_candles) - len(records),
            "latest_stored_timestamp": (
                latest_after.isoformat() if latest_after else None
            ),
        }
        run.save(update_fields=[
            "status", "records_seen", "records_inserted", "records_updated",
            "records_skipped", "finished_at", "details",
        ])

        return JsonResponse({
            "status": "success",
            "instrument_id": instrument.pk,
            "contract_symbol": instrument.provider_symbol,
            "candles_received": len(raw_candles),
            "eligible_candles": len(records),
            "inserted": result.inserted,
            "updated": 0,
            "skipped_existing": result.skipped,
            "latest_stored_timestamp": (
                latest_after.isoformat() if latest_after else None
            ),
            "message": "Manual Fyers candle refresh completed.",
        })

    except Exception as exc:
        # Do not return credential values or raw provider payloads.
        run.status = "failed"
        run.finished_at = timezone.now()
        run.error_message = f"{type(exc).__name__}: {str(exc)[:500]}"
        run.save(update_fields=["status", "finished_at", "error_message"])
        return JsonResponse({
            "status": "failed",
            "error": "refresh_failed",
            "detail": run.error_message,
        }, status=502)

@require_POST
def refresh_all_indicator_candles(request):
    """Refresh the nearest non-expired futures contract for each target symbol."""
    targets = (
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

    today = timezone.now().astimezone(IST).date()
    results = []

    # Select one nearest non-expired contract per underlying.
    contracts = (
        MarketInstrument.objects.filter(
            instrument_type="FUTURE",
            provider="FYERS",
            exchange="NSE",
            underlying_symbol__in=targets,
            expiry_date__gte=today,
        )
        .order_by("underlying_symbol", "expiry_date", "pk")
    )

    selected = {}
    for instrument in contracts:
        selected.setdefault(instrument.underlying_symbol, instrument)

    # Report symbols with no eligible contract instead of silently omitting them.
    for symbol in targets:
        if symbol not in selected:
            results.append({
                "symbol": symbol,
                "status": "failed",
                "error": "No registered non-expired futures contract.",
                "inserted": 0,
                "skipped": 0,
            })

    try:
        client = FyersReadOnlyClient()
        if not client.available:
            raise DataSourceError(client.status.reason)
        client.profile()
    except Exception as exc:
        # Client-level errors affect every selected contract.
        detail = f"{type(exc).__name__}: {str(exc)[:300]}"
        for symbol in targets:
            instrument = selected.get(symbol)
            if instrument is None:
                continue
            results.append({
                "symbol": symbol,
                "contract_symbol": instrument.provider_symbol,
                "expiry": (
                    instrument.expiry_date.isoformat()
                    if instrument.expiry_date else None
                ),
                "status": "failed",
                "error": detail,
                "inserted": 0,
                "skipped": 0,
            })
        failed = sum(item["status"] == "failed" for item in results)
        return JsonResponse({
            "status": "failed",
            "requested": len(targets),
            "succeeded": 0,
            "failed": failed,
            "results": results,
        }, status=502)

    for symbol in targets:
        instrument = selected.get(symbol)
        if instrument is None:
            continue

        started = timezone.now()
        run = DataUpdateRun.objects.create(
            dataset="candles",
            provider="FYERS",
            status="running",
            started_at=started,
            details={
                "instrument_id": instrument.pk,
                "underlying_symbol": symbol,
                "provider_symbol": instrument.provider_symbol,
                "mode": "manual_batch_insert_only",
            },
        )

        try:
            if not instrument.provider_symbol:
                raise DataSourceError("Missing Fyers provider symbol.")

            latest = HistoricalCandle.objects.filter(
                instrument=instrument,
                timeframe="1m",
            ).order_by("-timestamp").values_list("timestamp", flat=True).first()

            now_ist = timezone.now().astimezone(IST)
            if latest is not None:
                latest_ist = latest.astimezone(IST)
                start_date = min(
                    latest_ist.date() - timedelta(days=1),
                    now_ist.date() - timedelta(days=3),
                )
            else:
                start_date = now_ist.date() - timedelta(days=3)

            response = client.history(
                symbol=instrument.provider_symbol,
                resolution="1",
                range_from=start_date.isoformat(),
                range_to=now_ist.date().isoformat(),
                date_format="1",
                cont_flag="1",
            )

            raw_candles = response.get("candles", [])
            records = adapt_fyers_candles(
                response,
                provider_symbol=instrument.provider_symbol,
                timeframe="1m",
            )
            records = [
                record for record in records
                if _regular_session_candle(record)
            ]

            persistence = persist_candle_records(
                records,
                provider="FYERS",
                exchange="NSE",
            )

            latest_after = HistoricalCandle.objects.filter(
                instrument=instrument,
                timeframe="1m",
            ).order_by("-timestamp").values_list("timestamp", flat=True).first()

            run.status = "success"
            run.records_seen = len(raw_candles)
            run.records_inserted = persistence.inserted
            run.records_updated = 0
            run.records_skipped = persistence.skipped
            run.finished_at = timezone.now()
            run.details = {
                **run.details,
                "eligible_candles": len(records),
                "filtered_candles": len(raw_candles) - len(records),
                "latest_stored_timestamp": (
                    latest_after.isoformat() if latest_after else None
                ),
            }
            run.save(update_fields=[
                "status", "records_seen", "records_inserted",
                "records_updated", "records_skipped", "finished_at",
                "details",
            ])

            results.append({
                "symbol": symbol,
                "contract_symbol": instrument.provider_symbol,
                "expiry": (
                    instrument.expiry_date.isoformat()
                    if instrument.expiry_date else None
                ),
                "status": "success",
                "received": len(raw_candles),
                "eligible": len(records),
                "inserted": persistence.inserted,
                "skipped": persistence.skipped,
                "latest_stored_timestamp": (
                    latest_after.isoformat() if latest_after else None
                ),
            })

        except Exception as exc:
            detail = f"{type(exc).__name__}: {str(exc)[:300]}"
            run.status = "failed"
            run.finished_at = timezone.now()
            run.error_message = detail
            run.save(update_fields=[
                "status", "finished_at", "error_message",
            ])

            results.append({
                "symbol": symbol,
                "contract_symbol": instrument.provider_symbol,
                "expiry": (
                    instrument.expiry_date.isoformat()
                    if instrument.expiry_date else None
                ),
                "status": "failed",
                "error": detail,
                "inserted": 0,
                "skipped": 0,
            })

    succeeded = sum(item["status"] == "success" for item in results)
    failed = sum(item["status"] == "failed" for item in results)

    return JsonResponse({
        "status": (
            "success" if failed == 0
            else "partial" if succeeded > 0
            else "failed"
        ),
        "requested": len(targets),
        "succeeded": succeeded,
        "failed": failed,
        "total_inserted": sum(item.get("inserted", 0) for item in results),
        "total_skipped": sum(item.get("skipped", 0) for item in results),
        "results": results,
    })
