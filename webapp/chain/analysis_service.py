"""
Read-only BANKNIFTY analysis service.

Restrictions:
- Futures reads use the "default" database.
- Option-chain reads use the "options" database.
- No live API calls.
- No database writes.
- No refresh/importer calls.
"""

from datetime import timedelta
from decimal import Decimal

from django.utils import timezone

from .persistence_models import HistoricalCandle, MarketInstrument
from options_store.models import OptionChainSnapshot


UNDERLYING = "BANKNIFTY"
TIMEFRAME = "1m"


def _number(value):
    """Convert database numeric values to JSON-friendly floats."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _change(current, previous):
    """Return absolute and percentage change when both values are usable."""
    current = _number(current)
    previous = _number(previous)

    if current is None or previous is None:
        return {"absolute": None, "percent": None}

    absolute = current - previous
    percent = None if previous == 0 else (absolute / abs(previous)) * 100

    return {
        "absolute": round(absolute, 4),
        "percent": round(percent, 4) if percent is not None else None,
    }


def _iso(value):
    return value.isoformat() if value is not None else None


def _freshness(timestamp):
    """Describe record age without assuming a fixed market schedule."""
    if timestamp is None:
        return {
            "timestamp": None,
            "age_minutes": None,
            "status": "NO DATA",
        }

    now = timezone.now()
    if timezone.is_naive(timestamp):
        timestamp = timezone.make_aware(
            timestamp, timezone.get_current_timezone()
        )

    age_minutes = max(0, int((now - timestamp).total_seconds() / 60))

    if age_minutes <= 5:
        status = "RECENT"
    elif age_minutes <= 30:
        status = "AGING"
    else:
        status = "STALE"

    return {
        "timestamp": _iso(timestamp),
        "age_minutes": age_minutes,
        "status": status,
    }


def get_futures_summary():
    """
    Return the latest stored BANKNIFTY futures candle per contract,
    plus the preceding candle for that same contract.
    """
    instruments = (
        MarketInstrument.objects.using("default")
        .filter(
            instrument_type__iexact="FUTURE",
            symbol__icontains=UNDERLYING,
        )
        .order_by("expiry_date", "symbol")
    )

    contracts = []

    for instrument in instruments:
        candles = HistoricalCandle.objects.using("default").filter(
            instrument_id=instrument.pk,
            timeframe=TIMEFRAME,
        )

        latest = candles.order_by("-timestamp").first()
        if latest is None:
            continue

        previous = candles.filter(
            timestamp__lt=latest.timestamp
        ).order_by("-timestamp").first()

        previous_close = previous.close_price if previous else None
        previous_oi = previous.open_interest if previous else None

        close_change = _change(latest.close_price, previous_close)
        oi_change = _change(latest.open_interest, previous_oi)
        volume_change = _change(
            latest.volume,
            previous.volume if previous else None,
        )

        price_direction = close_change["absolute"]
        oi_direction = oi_change["absolute"]

        if price_direction is None or oi_direction is None:
            buildup = "INSUFFICIENT DATA"
        elif price_direction > 0 and oi_direction > 0:
            buildup = "LONG BUILDUP"
        elif price_direction < 0 and oi_direction > 0:
            buildup = "SHORT BUILDUP"
        elif price_direction > 0 and oi_direction < 0:
            buildup = "SHORT COVERING"
        elif price_direction < 0 and oi_direction < 0:
            buildup = "LONG UNWINDING"
        else:
            buildup = "NEUTRAL / MIXED"

        contracts.append({
            "instrument_id": instrument.pk,
            "symbol": instrument.symbol,
            "expiry_date": (
                instrument.expiry_date.isoformat()
                if instrument.expiry_date else None
            ),
            "timeframe": latest.timeframe,
            "latest_timestamp": _iso(latest.timestamp),
            "freshness": _freshness(latest.timestamp),
            "close": _number(latest.close_price),
            "previous_close": _number(previous_close),
            "price_change": close_change,
            "open_interest": _number(latest.open_interest),
            "previous_open_interest": _number(previous_oi),
            "oi_change": oi_change,
            "volume": _number(latest.volume),
            "previous_volume": _number(
                previous.volume if previous else None
            ),
            "volume_change": volume_change,
            "price_oi_interpretation": buildup,
        })

    contracts.sort(
        key=lambda item: (
            item["expiry_date"] is None,
            item["expiry_date"] or "",
        )
    )

    return {
        "underlying": UNDERLYING,
        "database_alias": "default",
        "timeframe": TIMEFRAME,
        "contract_count": len(contracts),
        "contracts": contracts,
    }


def get_options_summary():
    """
    Compare the latest two stored snapshots for the same BANKNIFTY expiry.
    Snapshot-to-snapshot OI changes are calculated here rather than trusting
    the source-provided oi_change field.
    """
    snapshots = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol__iexact=UNDERLYING,
    )

    latest = snapshots.order_by("-observed_at").first()

    if latest is None:
        return {
            "underlying": UNDERLYING,
            "database_alias": "options",
            "status": "NO DATA",
            "latest_snapshot": None,
            "previous_snapshot": None,
            "contracts": [],
            "warnings": ["No stored BANKNIFTY option-chain snapshots found."],
        }

    same_expiry = snapshots.filter(expiry_date=latest.expiry_date)
    latest_time = latest.observed_at

    latest_rows = list(
        same_expiry.filter(observed_at=latest_time)
        .order_by("strike_price", "option_type")
    )

    previous_time = (
        same_expiry.filter(observed_at__lt=latest_time)
        .order_by("-observed_at")
        .values_list("observed_at", flat=True)
        .first()
    )

    previous_rows = []
    if previous_time is not None:
        previous_rows = list(
            same_expiry.filter(observed_at=previous_time)
            .order_by("strike_price", "option_type")
        )

    previous_by_contract = {
        (row.strike_price, row.option_type): row
        for row in previous_rows
    }

    contracts = []
    for row in latest_rows:
        previous = previous_by_contract.get(
            (row.strike_price, row.option_type)
        )

        oi_delta = _change(
            row.open_interest,
            previous.open_interest if previous else None,
        )
        volume_delta = _change(
            row.volume,
            previous.volume if previous else None,
        )

        # Volume may reset or decrease across sessions. Do not interpret
        # a decrease as negative activity when snapshots are not comparable.
        same_session = (
            previous is not None
            and previous.observed_at.date() == row.observed_at.date()
        )
        if not same_session:
            volume_delta = {"absolute": None, "percent": None}

        contracts.append({
            "strike": _number(row.strike_price),
            "option_type": row.option_type,
            "option_symbol": row.option_symbol,
            "last_price": _number(row.last_price),
            "previous_last_price": _number(
                previous.last_price if previous else None
            ),
            "price_change": _change(
                row.last_price,
                previous.last_price if previous else None,
            ),
            "open_interest": _number(row.open_interest),
            "previous_open_interest": _number(
                previous.open_interest if previous else None
            ),
            "oi_change": oi_delta,
            "volume": _number(row.volume),
            "previous_volume": _number(
                previous.volume if previous else None
            ),
            "volume_change": volume_delta,
            "implied_volatility": _number(row.implied_volatility),
            "delta": _number(row.delta),
            "gamma": _number(row.gamma),
            "theta": _number(row.theta),
            "vega": _number(row.vega),
            "underlying_price": _number(row.underlying_price),
        })

    strikes = sorted({
        item["strike"] for item in contracts
        if item["strike"] is not None
    })

    call_oi = sum(
        item["open_interest"] or 0
        for item in contracts if item["option_type"] == "CE"
    )
    put_oi = sum(
        item["open_interest"] or 0
        for item in contracts if item["option_type"] == "PE"
    )
    call_volume = sum(
        item["volume"] or 0
        for item in contracts if item["option_type"] == "CE"
    )
    put_volume = sum(
        item["volume"] or 0
        for item in contracts if item["option_type"] == "PE"
    )

    spot = _number(latest.underlying_price)
    atm_strike = min(
        strikes,
        key=lambda strike: abs(strike - spot),
    ) if strikes and spot is not None else None

    warnings = []
    if len(strikes) < 11:
        warnings.append(
            "Fewer than 11 strikes are present; OI walls, PCR and max-pain "
            "interpretations may have limited coverage."
        )
    if previous_time is None:
        warnings.append(
            "No earlier snapshot for this expiry; snapshot-to-snapshot "
            "changes are unavailable."
        )

    return {
        "underlying": UNDERLYING,
        "database_alias": "options",
        "status": "OK",
        "expiry_date": (
            latest.expiry_date.isoformat() if latest.expiry_date else None
        ),
        "latest_snapshot": {
            "observed_at": _iso(latest_time),
            "freshness": _freshness(latest_time),
            "underlying_price": spot,
            "contract_count": len(latest_rows),
            "strike_count": len(strikes),
        },
        "previous_snapshot": {
            "observed_at": _iso(previous_time),
            "freshness": _freshness(previous_time),
        } if previous_time is not None else None,
        "atm_strike": atm_strike,
        "call_open_interest": call_oi,
        "put_open_interest": put_oi,
        "pcr_oi": round(put_oi / call_oi, 4) if call_oi else None,
        "call_volume": call_volume,
        "put_volume": put_volume,
        "pcr_volume": (
            round(put_volume / call_volume, 4) if call_volume else None
        ),
        "coverage": {
            "strike_count": len(strikes),
            "minimum_strike": min(strikes) if strikes else None,
            "maximum_strike": max(strikes) if strikes else None,
        },
        "contracts": contracts,
        "warnings": warnings,
    }


def get_analysis_snapshot():
    """
    Combined read-only snapshot for future Overview and RL Agent pages.
    Errors are allowed to propagate to the caller for clear logging.
    """
    return {
        "generated_at": _iso(timezone.now()),
        "underlying": UNDERLYING,
        "futures": get_futures_summary(),
        "options": get_options_summary(),
    }
