"""Read-only data API for the Advanced Strategy Builder."""

from datetime import date, datetime, time, timedelta

from django.http import HttpRequest, JsonResponse
from django.utils import timezone
from django.views.decorators.http import require_GET

from options_store.models import OptionChainSnapshot

from .market_data import LOT_SIZES, SUPPORTED_SYMBOLS


def _next_month_start(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def _number(value):
    return float(value) if value is not None else None


def _integer(value):
    return int(value) if value is not None else None


@require_GET
def strategy_builder_data(request: HttpRequest) -> JsonResponse:
    """Return one consistent saved FYERS snapshot for strategy analysis.

    This endpoint never refreshes market data and never writes to a database.
    Only eligible expiries in the current calendar month are returned.
    """
    symbol = (request.GET.get("symbol") or "BANKNIFTY").strip().upper()

    if symbol not in SUPPORTED_SYMBOLS:
        return JsonResponse(
            {
                "error": "unsupported_symbol",
                "detail": "This instrument is not supported.",
                "supported_symbols": list(SUPPORTED_SYMBOLS),
            },
            status=400,
        )

    today = timezone.localdate()
    month_start = today.replace(day=1)
    next_month_start = _next_month_start(today)

    base = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol=symbol,
        source="FYERS",
        expiry_date__gte=today,
        expiry_date__lt=next_month_start,
    )

    # Expired contracts are excluded. Never roll into a later calendar month.
    expiry_date = base.order_by("expiry_date").values_list(
        "expiry_date", flat=True
    ).first()

    if expiry_date is None:
        return JsonResponse(
            {
                "error": "no_eligible_expiry",
                "symbol": symbol,
                "today": today.isoformat(),
                "expiry_policy": "CURRENT_CALENDAR_MONTH_ONLY",
                "detail": (
                    "No unexpired current-calendar-month FYERS snapshot "
                    "is available. Refresh the existing Options page if "
                    "appropriate; this endpoint does not refresh data."
                ),
                "data_source": "STORED_FYERS",
                "demo_fallback": False,
            },
            status=404,
        )

    expiry_query = base.filter(expiry_date=expiry_date)
    latest = expiry_query.order_by("-observed_at").first()

    if latest is None:
        return JsonResponse(
            {
                "error": "stored_data_unavailable",
                "symbol": symbol,
                "expiry": expiry_date.isoformat(),
            },
            status=503,
        )

    snapshot_time = latest.observed_at
    records = list(
        expiry_query.filter(observed_at=snapshot_time).order_by(
            "strike_price", "option_type"
        )
    )

    if not records:
        return JsonResponse(
            {
                "error": "empty_snapshot",
                "symbol": symbol,
                "expiry": expiry_date.isoformat(),
            },
            status=503,
        )

    spot = next(
        (
            _number(row.underlying_price)
            for row in records
            if row.underlying_price is not None
        ),
        None,
    )

    grouped = {}
    for row in records:
        strike = _number(row.strike_price)
        if strike is None or row.option_type not in ("CE", "PE"):
            continue

        grouped.setdefault(strike, {})[row.option_type] = {
            "option_symbol": row.option_symbol,
            "ltp": _number(row.last_price),
            "bid": _number(row.bid_price),
            "ask": _number(row.ask_price),
            "iv": _number(row.implied_volatility),
            "delta": _number(row.delta),
            "gamma": _number(row.gamma),
            "theta": _number(row.theta),
            "vega": _number(row.vega),
            "open_interest": _integer(row.open_interest),
            "previous_open_interest": _integer(row.previous_open_interest),
            "oi_change": _integer(row.oi_change),
            "volume": _integer(row.volume),
        }

    strikes = sorted(grouped)
    if not strikes:
        return JsonResponse(
            {
                "error": "empty_snapshot",
                "detail": "No valid CE/PE strikes found.",
            },
            status=503,
        )

    rows = []
    for strike in strikes:
        ce = grouped[strike].get("CE")
        pe = grouped[strike].get("PE")
        rows.append(
            {
                "strike": strike,
                "is_atm": False,
                "ce": ce,
                "pe": pe,
            }
        )

    atm = min(strikes, key=lambda value: abs(value - spot)) if spot else None
    for row in rows:
        row["is_atm"] = row["strike"] == atm

    strike_steps = [
        strikes[index] - strikes[index - 1]
        for index in range(1, len(strikes))
        if strikes[index] > strikes[index - 1]
    ]

    ce_oi = sum(
        (grouped[strike].get("CE") or {}).get("open_interest") or 0
        for strike in strikes
    )
    pe_oi = sum(
        (grouped[strike].get("PE") or {}).get("open_interest") or 0
        for strike in strikes
    )
    ce_volume = sum(
        (grouped[strike].get("CE") or {}).get("volume") or 0
        for strike in strikes
    )
    pe_volume = sum(
        (grouped[strike].get("PE") or {}).get("volume") or 0
        for strike in strikes
    )

    now = timezone.now()
    age_seconds = max(0, (now - snapshot_time).total_seconds())
    age_minutes = int(age_seconds // 60)

    # A timestamp is recording time, not proof that quotes were live.
    return JsonResponse(
        {
            "symbol": symbol,
            "spot": spot,
            "atm": atm,
            "lot_size": LOT_SIZES.get(symbol),
            "expiry": expiry_date.isoformat(),
            "expiry_policy": "CURRENT_CALENDAR_MONTH_ONLY",
            "strike_step": min(strike_steps) if strike_steps else None,
            "rows": rows,
            "strike_count": len(rows),
            "data_source": "STORED_FYERS",
            "demo_fallback": False,
            "snapshot_timestamp": snapshot_time.isoformat(),
            "snapshot_age_minutes": age_minutes,
            "snapshot_note": (
                "Timestamp indicates when the snapshot was saved, not "
                "necessarily when exchange quotes were observed."
            ),
            "summary": {
                "ce_total_oi": ce_oi,
                "pe_total_oi": pe_oi,
                "pcr": pe_oi / ce_oi if ce_oi else None,
                "ce_total_volume": ce_volume,
                "pe_total_volume": pe_volume,
            },
        }
    )
