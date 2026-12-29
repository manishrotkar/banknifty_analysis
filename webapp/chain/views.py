"""Read-only JSON APIs and dashboard views for Isoquant.

Market-data endpoints read from PostgreSQL. No broker order endpoints.
The option-chain API reads saved Fyers snapshots from the options database.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from django.db.models import Count, Max, Min, Q
from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from django.views.decorators.http import require_http_methods

from options_store.models import (
    OptionChainAggregateSnapshot,
    OptionChainSnapshot,
)

from .futures_refresh import (
    CONTRACTS_PER_UNDERLYING,
    TARGET_UNDERLYINGS,
    current_futures_by_underlying,
    refresh_current_futures,
)
from .market_data import LOT_SIZES, SUPPORTED_SYMBOLS, get_market_data
from .strategy_builder import StrategyBuilderService
from .persistence_models import HistoricalCandle, MarketInstrument


def _json_response(payload: Any, status: int = 200) -> HttpResponse:
    return HttpResponse(
        json.dumps(payload, default=str),
        content_type="application/json",
        status=status,
    )


@ensure_csrf_cookie
def futures_dashboard(request: HttpRequest) -> HttpResponse:
    """React-based dashboard served by Django."""
    return render(request, "chain/futures_dashboard.html")


@ensure_csrf_cookie
def options_dashboard(request: HttpRequest) -> HttpResponse:
    """Read-only option-chain terminal."""
    return render(request, "chain/options_dashboard.html")


@ensure_csrf_cookie
def indicators_dashboard(request: HttpRequest) -> HttpResponse:
    """Technical indicators dashboard served by Django."""
    return render(request, "chain/indicators_dashboard.html")


def api_index(request: HttpRequest) -> HttpResponse:
    return _json_response({
        "service": "isoquant market-data API",
        "version": "1.1",
        "endpoints": [
            "/api/futures/",
            "/api/futures/candles/?instrument_id=...",
            "/api/futures/refresh/",
            "/api/option-chain/",
            "/api/options/refresh/",
            "/api/strategy/",
        ],
        "mode": get_market_data().source,
    })


@require_http_methods(["GET"])
def futures_instruments(request: HttpRequest) -> HttpResponse:
    """Return the current three futures contracts per configured underlying."""
    underlying = (request.GET.get("symbol") or "").strip().upper()

    if underlying and underlying not in TARGET_UNDERLYINGS:
        return _json_response({
            "error": "unsupported_symbol",
            "detail": (
                "This Futures dashboard supports BANKNIFTY "
                "and its 11 banking stocks."
            ),
            "supported_symbols": list(TARGET_UNDERLYINGS),
        }, status=400)

    selected = current_futures_by_underlying()
    instruments = []

    for symbol in TARGET_UNDERLYINGS:
        if underlying and symbol != underlying:
            continue
        instruments.extend(selected.get(symbol, []))

    instruments.sort(
        key=lambda inst: (
            inst.underlying_symbol,
            inst.expiry_date,
            inst.provider_symbol,
        )
    )

    items = []

    for inst in instruments:
        candle_filter = Q(candles__timeframe="1m")

        annotated = MarketInstrument.objects.filter(pk=inst.pk).annotate(
            candle_count=Count("candles", filter=candle_filter),
            first_timestamp=Min("candles__timestamp", filter=candle_filter),
            last_timestamp=Max("candles__timestamp", filter=candle_filter),
        ).get()

        latest = HistoricalCandle.objects.filter(
            instrument=inst,
            timeframe="1m",
        ).order_by("-timestamp").first()

        items.append({
            "id": annotated.pk,
            "symbol": annotated.underlying_symbol or annotated.symbol,
            "contract_symbol": annotated.provider_symbol,
            "expiry": (
                annotated.expiry_date.isoformat()
                if annotated.expiry_date else None
            ),
            "exchange": annotated.exchange,
            "candle_count": annotated.candle_count,
            "first_timestamp": annotated.first_timestamp,
            "last_timestamp": annotated.last_timestamp,
            "latest": None if latest is None else {
                "timestamp": latest.timestamp,
                "open": latest.open_price,
                "high": latest.high_price,
                "low": latest.low_price,
                "close": latest.close_price,
                "volume": latest.volume,
                "open_interest": latest.open_interest,
                "source": latest.source,
            },
        })

    return _json_response({
        "count": len(items),
        "data_source": "STORED",
        "contract_policy": (
            f"Current non-expired contracts only; up to "
            f"{CONTRACTS_PER_UNDERLYING} earliest expiries per underlying."
        ),
        "symbols": sorted({item["symbol"] for item in items}),
        "instruments": items,
    })


@require_http_methods(["POST"])
def refresh_futures(request: HttpRequest) -> HttpResponse:
    """Refresh current futures for all dashboard underlyings from Fyers."""
    payload = refresh_current_futures()
    status = (
        200
        if payload["status"] in {"success", "partial"}
        else 502
    )
    return _json_response(payload, status=status)


@require_http_methods(["POST"])

@require_http_methods(["POST"])
def refresh_options(request: HttpRequest) -> HttpResponse:
    """Refresh the next two monthly Fyers expiries in the options database."""

    from options_store.importer import (
        OptionsRefreshAlreadyRunning,
        refresh_all_options,
    )

    try:
        payload = refresh_all_options()

    except OptionsRefreshAlreadyRunning as exc:
        return _json_response(
            {
                "status": "skipped",
                "data_source": "FYERS",
                "error": "refresh_already_running",
                "detail": str(exc),
                "results": [],
            },
            status=409,
        )

    except Exception as exc:
        # Do not substitute demo data when the Fyers refresh fails.
        payload = {
            "status": "failed",
            "data_source": "FYERS",
            "error": "refresh_failed",
            "detail": f"{type(exc).__name__}: {str(exc)[:300]}",
            "results": [],
        }
        return _json_response(payload, status=502)

    total = payload.get("total_underlyings", 0)
    succeeded = payload.get("succeeded", 0)
    partial = payload.get("partial", 0)
    completed = succeeded + partial

    if total > 0 and succeeded == total:
        payload["status"] = "success"
    elif completed > 0:
        payload["status"] = "partial"
    else:
        payload["status"] = "failed"

    payload["data_source"] = "FYERS"

    status = (
        200
        if payload["status"] in {"success", "partial"}
        else 502
    )

    return _json_response(payload, status=status)


@require_http_methods(["GET"])
def futures_candles(request: HttpRequest) -> HttpResponse:
    """Return bounded candle history for one registered futures contract."""
    raw_id = request.GET.get("instrument_id")

    if not raw_id or not raw_id.isdigit():
        return _json_response({
            "error": "instrument_id_required",
            "detail": "Pass a valid instrument_id from /api/futures/.",
        }, status=400)

    try:
        instrument = MarketInstrument.objects.get(
            pk=int(raw_id),
            instrument_type="FUTURE",
        )
    except MarketInstrument.DoesNotExist:
        return _json_response(
            {"error": "instrument_not_found"},
            status=404,
        )

    try:
        limit = int(request.GET.get("limit", "500"))
    except ValueError:
        return _json_response({"error": "invalid_limit"}, status=400)

    limit = max(1, min(limit, 2000))

    qs = HistoricalCandle.objects.filter(
        instrument=instrument,
        timeframe="1m",
    )

    start = request.GET.get("start")
    end = request.GET.get("end")

    if start:
        qs = qs.filter(timestamp__date__gte=start)
    if end:
        qs = qs.filter(timestamp__date__lte=end)

    total = qs.count()

    rows = list(
        qs.order_by("-timestamp").values(
            "timestamp",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "volume",
            "open_interest",
        )[:limit]
    )
    rows.reverse()

    return _json_response({
        "instrument": {
            "id": instrument.pk,
            "symbol": instrument.underlying_symbol or instrument.symbol,
            "contract_symbol": instrument.provider_symbol,
            "expiry": instrument.expiry_date,
        },
        "total_matching": total,
        "returned": len(rows),
        "limit": limit,
        "candles": [{
            "timestamp": row["timestamp"],
            "open": row["open_price"],
            "high": row["high_price"],
            "low": row["low_price"],
            "close": row["close_price"],
            "volume": row["volume"],
            "open_interest": row["open_interest"],
        } for row in rows],
    })


@require_http_methods(["GET"])
def option_chain(request: HttpRequest) -> HttpResponse:
    """Return the latest saved Fyers option-chain snapshot; never use demo data."""
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()

    if symbol not in SUPPORTED_SYMBOLS:
        return _json_response({
            "error": "unsupported_symbol",
            "detail": (
                f"Option-chain data for {symbol!r} is not configured. "
                f"Supported symbols: {', '.join(SUPPORTED_SYMBOLS)}."
            ),
            "requested_symbol": symbol,
            "supported_symbols": list(SUPPORTED_SYMBOLS),
            "demo_fallback": False,
        }, status=400)

    # Explicitly query the separate options database.
    base = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol=symbol,
        source="FYERS",
    )

    # Never expose expired contracts in the live option-chain selector.
    today = timezone.localdate()
    expiry_dates = sorted(
        expiry for expiry in set(base.values_list("expiry_date", flat=True))
        if expiry and expiry >= today
    )
    expiry_dates = expiry_dates[:2]
    expiries = [expiry.isoformat() for expiry in expiry_dates]
    requested_expiry = (request.GET.get("expiry") or "").strip()

    if not expiries:
        return _json_response({
            "error": "stored_data_unavailable",
            "detail": (
                f"No unexpired option-chain snapshots are available for "
                f"{symbol}. Use Refresh to import upcoming monthly expiries."
            ),
            "requested_symbol": symbol,
            "available_expiries": [],
            "data_source": "STORED_FYERS",
            "demo_fallback": False,
        }, status=503)

    if requested_expiry:
        if requested_expiry not in expiries:
            return _json_response({
                "error": "invalid_expiry",
                "detail": (
                    f"Expiry {requested_expiry!r} is expired or is not "
                    f"among the two available upcoming expiries for {symbol}."
                ),
                "available_expiries": expiries,
                "demo_fallback": False,
            }, status=400)
        expiry_date = requested_expiry
    else:
        # Always default to the nearest available upcoming expiry.
        expiry_date = expiries[0]


    expiry_query = base.filter(expiry_date=expiry_date)
    latest_expiry_record = expiry_query.order_by("-observed_at").first()

    if latest_expiry_record is None:
        return _json_response({
            "error": "stored_data_unavailable",
            "detail": f"No saved snapshot is available for expiry {expiry_date}.",
            "available_expiries": expiries,
            "demo_fallback": False,
        }, status=503)

    # All rows from one importer run share the same observed_at timestamp.
    snapshot_time = latest_expiry_record.observed_at
    snapshot = list(
        expiry_query.filter(observed_at=snapshot_time)
        .order_by("strike_price", "option_type")
    )

    if not snapshot:
        return _json_response({
            "error": "empty_snapshot",
            "detail": "The latest saved snapshot contains no option contracts.",
            "demo_fallback": False,
        }, status=503)

    def number(value):
        return float(value) if value is not None else None

    def integer(value):
        return int(value) if value is not None else None

    spot = next(
        (
            number(record.underlying_price)
            for record in snapshot
            if record.underlying_price is not None
        ),
        None,
    )

    grouped = defaultdict(dict)

    for record in snapshot:
        strike = number(record.strike_price)

        if strike is None or record.option_type not in ("CE", "PE"):
            continue

        grouped[strike][record.option_type] = {
            "open_interest": integer(record.open_interest),
            "change_in_oi": integer(record.oi_change),
            "volume": integer(record.volume),
            "ltp": number(record.last_price),
            "iv": number(record.implied_volatility),
            "bid": number(record.bid_price),
            "ask": number(record.ask_price),
            "symbol": record.option_symbol,
        }

    strikes = sorted(grouped.keys())

    if not strikes:
        return _json_response({
            "error": "empty_snapshot",
            "detail": "No valid CE/PE strikes were found in the saved snapshot.",
            "demo_fallback": False,
        }, status=503)

    def side_data(strike, option_type):
        return grouped[strike].get(option_type, {
            "open_interest": None,
            "change_in_oi": None,
            "volume": None,
            "ltp": None,
            "iv": None,
            "bid": None,
            "ask": None,
            "symbol": None,
        })

    rows = []
    ce_total_oi = 0
    pe_total_oi = 0
    ce_total_volume = 0
    pe_total_volume = 0

    for strike in strikes:
        ce = side_data(strike, "CE")
        pe = side_data(strike, "PE")

        ce_total_oi += ce["open_interest"] or 0
        pe_total_oi += pe["open_interest"] or 0
        ce_total_volume += ce["volume"] or 0
        pe_total_volume += pe["volume"] or 0

        rows.append({
            "strike": strike,
            "is_atm": False,
            "ce": ce,
            "pe": pe,
        })

    atm = (
        min(strikes, key=lambda strike: abs(strike - spot))
        if spot is not None
        else None
    )

    for row in rows:
        row["is_atm"] = row["strike"] == atm

    strike_gaps = [
        strikes[index] - strikes[index - 1]
        for index in range(1, len(strikes))
        if strikes[index] > strikes[index - 1]
    ]
    strike_step = min(strike_gaps) if strike_gaps else None

    # Estimate max pain using available OI and each available settlement strike.
    payouts = {}

    for settlement in strikes:
        payout = 0

        for strike in strikes:
            ce_oi = side_data(strike, "CE")["open_interest"] or 0
            pe_oi = side_data(strike, "PE")["open_interest"] or 0

            # Call payout when settlement is above the call strike.
            payout += ce_oi * max(settlement - strike, 0)

            # Put payout when settlement is below the put strike.
            payout += pe_oi * max(strike - settlement, 0)

        payouts[settlement] = payout

    max_pain = min(payouts, key=payouts.get) if payouts else None

    # Contract-level PCR is calculated from the returned strike rows.
    # Keep it separate because FYERS aggregate OI can cover a wider set
    # of contracts than the option-chain rows returned by the API.
    contract_pcr = pe_total_oi / ce_total_oi if ce_total_oi else None

    # Prefer FYERS aggregate OI saved for this exact underlying, expiry,
    # and importer snapshot timestamp. Fall back explicitly when absent.
    aggregate_snapshot = (
        OptionChainAggregateSnapshot.objects.using("options")
        .filter(
            underlying_symbol=symbol,
            expiry_date=expiry_date,
            observed_at=snapshot_time,
            source="FYERS",
        )
        .first()
    )

    if aggregate_snapshot is not None and aggregate_snapshot.call_oi > 0:
        pcr = aggregate_snapshot.put_oi / aggregate_snapshot.call_oi
        pcr_source = "FYERS_AGGREGATE"
        aggregate_call_oi = aggregate_snapshot.call_oi
        aggregate_put_oi = aggregate_snapshot.put_oi
    else:
        pcr = contract_pcr
        pcr_source = "CONTRACT_FALLBACK"
        aggregate_call_oi = None
        aggregate_put_oi = None

    # This is database-recording time, not necessarily exchange quote time.
    age_seconds = (
        timezone.now() - snapshot_time
    ).total_seconds()
    snapshot_age_minutes = max(0, int(age_seconds // 60))

    return _json_response({
        "symbol": symbol,
        "expiry": expiry_date,
        "expiries": expiries,
        "spot": spot,
        "atm": atm,
        "lot_size": LOT_SIZES.get(symbol),
        "strike_step": strike_step,
        "rows": rows,
        "strike_pairs_returned": len(rows),
        "data_source": "STORED_FYERS",
        "demo_fallback": False,
        "snapshot_timestamp": snapshot_time.isoformat(),
        "snapshot_age_minutes": snapshot_age_minutes,
        "snapshot_note": (
            "This timestamp records when the snapshot was saved. "
            "It does not confirm the original exchange quote time or "
            "that the market data is currently live."
        ),
        "summary": {
            "pcr": round(pcr, 4) if pcr is not None else None,
            "pcr_source": pcr_source,
            "contract_pcr": (
                round(contract_pcr, 4)
                if contract_pcr is not None else None
            ),
            "aggregate_call_oi": aggregate_call_oi,
            "aggregate_put_oi": aggregate_put_oi,
            "max_pain": max_pain,
            "ce_total_oi": ce_total_oi,
            "pe_total_oi": pe_total_oi,
            "ce_total_volume": ce_total_volume,
            "pe_total_volume": pe_total_volume,
            "atm_strike": atm,
        },
    })


@require_http_methods(["POST"])
@csrf_exempt  # Retained from existing JSON API; add authentication before deployment.
def strategy(request: HttpRequest) -> HttpResponse:
    try:
        body = json.loads(request.body or b"{}")
    except json.JSONDecodeError as exc:
        return _json_response({
            "error": "invalid_json",
            "detail": str(exc),
        }, status=400)

    if not isinstance(body, dict):
        return _json_response({
            "error": "invalid_payload",
            "detail": "expected a JSON object",
        }, status=400)

    expiry = body.get("expiry")
    legs_raw = body.get("legs", [])

    if not isinstance(legs_raw, list) or not legs_raw:
        return _json_response({
            "error": "invalid_payload",
            "detail": "'legs' must be a non-empty list",
        }, status=400)

    definition = {
        "name": body.get("name", "Unnamed"),
        "expiry": expiry,
        "legs": legs_raw,
    }

    try:
        result = StrategyBuilderService().analyze(definition)
    except ValueError as exc:
        return _json_response({
            "error": "invalid_strategy",
            "detail": str(exc),
        }, status=400)
    except Exception as exc:
        return _json_response({
            "error": "internal_error",
            "detail": str(exc),
        }, status=500)

    return _json_response({
        "name": definition["name"],
        "expiry": expiry,
        "data_source": result.data_source,
        "result": result.as_dict(),
    })


# Strategy Builder UI skeleton. No market-data access in these page views.
STRATEGY_BUILDER_INSTRUMENTS = (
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

STRATEGY_BUILDER_PAGES = (
    {
        "slug": "bull-call-spread",
        "name": "Bull Call Spread",
        "category": "Bullish · Debit",
        "description": "A defined-risk bullish strategy using a long call and a short call.",
        "legs": (
            {"action": "BUY", "option": "CALL"},
            {"action": "SELL", "option": "CALL"},
        ),
    },
    {
        "slug": "bear-put-spread",
        "name": "Bear Put Spread",
        "category": "Bearish · Debit",
        "description": "A defined-risk bearish strategy using a long put and a short put.",
        "legs": (
            {"action": "BUY", "option": "PUT"},
            {"action": "SELL", "option": "PUT"},
        ),
    },
    {
        "slug": "bull-put-spread",
        "name": "Bull Put Spread",
        "category": "Bullish · Credit",
        "description": "A bullish-to-neutral credit spread with defined risk.",
        "legs": (
            {"action": "SELL", "option": "PUT"},
            {"action": "BUY", "option": "PUT"},
        ),
    },
    {
        "slug": "bear-call-spread",
        "name": "Bear Call Spread",
        "category": "Bearish · Credit",
        "description": "A bearish-to-neutral credit spread with defined risk.",
        "legs": (
            {"action": "SELL", "option": "CALL"},
            {"action": "BUY", "option": "CALL"},
        ),
    },
    {
        "slug": "iron-condor",
        "name": "Iron Condor",
        "category": "Range-bound",
        "description": "A four-leg, defined-risk strategy for a range-bound outlook.",
        "legs": (
            {"action": "BUY", "option": "PUT"},
            {"action": "SELL", "option": "PUT"},
            {"action": "SELL", "option": "CALL"},
            {"action": "BUY", "option": "CALL"},
        ),
    },
    {
        "slug": "long-straddle",
        "name": "Long Straddle",
        "category": "Volatility · Debit",
        "description": "A long call and long put at the same strike.",
        "legs": (
            {"action": "BUY", "option": "CALL"},
            {"action": "BUY", "option": "PUT"},
        ),
    },
    {
        "slug": "long-strangle",
        "name": "Long Strangle",
        "category": "Volatility · Debit",
        "description": "A long call and long put at different strikes.",
        "legs": (
            {"action": "BUY", "option": "CALL"},
            {"action": "BUY", "option": "PUT"},
        ),
    },
)


def _strategy_builder_context(request, selected_strategy=None):
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()
    if symbol not in STRATEGY_BUILDER_INSTRUMENTS:
        symbol = "BANKNIFTY"
    return {
        "instruments": STRATEGY_BUILDER_INSTRUMENTS,
        "strategies": STRATEGY_BUILDER_PAGES,
        "selected_symbol": symbol,
        "selected_strategy": selected_strategy,
    }


def strategy_builder_dashboard(request: HttpRequest) -> HttpResponse:
    """Serve the Strategy Builder landing page without querying market data."""
    return render(
        request,
        "chain/strategy_builder.html",
        _strategy_builder_context(request),
    )


def strategy_skeleton_page(
    request: HttpRequest,
    strategy_slug: str,
) -> HttpResponse:
    """Serve one strategy's UI skeleton without querying market data."""
    selected = next(
        (item for item in STRATEGY_BUILDER_PAGES
         if item["slug"] == strategy_slug),
        None,
    )
    if selected is None:
        from django.http import Http404
        raise Http404("Unknown strategy")
    return render(
        request,
        "chain/strategy_builder.html",
        _strategy_builder_context(request, selected),
    )
