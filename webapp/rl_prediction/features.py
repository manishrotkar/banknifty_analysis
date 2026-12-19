
from django.db.models import Max
from django.utils import timezone

from options_store.models import (
    OptionChainSnapshot,
    OptionChainAggregateSnapshot,
)
from prediction_store.models import (
    PredictionAggregateCandle,
    PredictionFutureContract,
)

from .data.futures_repository import SUPPORTED_SYMBOLS


PREDICTION_DB = "prediction"
FIVE_MINUTE_TIMEFRAME = "5m"
SUPPORTED_TIMEFRAMES = ("5m", "15m", "1h", "1d")
FUTURES_DATA_SOURCE = "isoquant_prediction.prediction_aggregate_candle"
INDEX_DATA_SOURCE = "isoquant_prediction.prediction_aggregate_candle"
OPTIONS_DATA_SOURCE = "options.OptionChainSnapshot"


def _ema(values, period):
    if len(values) < period:
        return None

    alpha = 2 / (period + 1)
    result = sum(values[:period]) / period

    for value in values[period:]:
        result = alpha * value + (1 - alpha) * result

    return result


def _rsi(values, period=14):
    if len(values) <= period:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(change, 0) for change in changes[-period:]]
    losses = [max(-change, 0) for change in changes[-period:]]

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:
        return 100.0 if avg_gain else 50.0

    return 100 - (100 / (1 + avg_gain / avg_loss))


def _base_features(symbol, timeframe, extracted_at):
    """Return status fields that are always present in the API response."""
    return {
        "instrument": symbol,
        "timeframe": timeframe,
        "extracted_at": extracted_at.isoformat(),

        "futures_data_source": FUTURES_DATA_SOURCE,
        "index_data_source": INDEX_DATA_SOURCE,
        "options_data_source": OPTIONS_DATA_SOURCE,

        "current_contract": None,
        "current_expiry": None,
        "next_contract": None,
        "next_expiry": None,

        "futures_status": "missing_contract",
        "futures_status_detail": (
            "No active current futures contract is registered."
        ),

        "options_available": False,
        "options_status": "not_evaluated",
        "options_status_detail": (
            f"Options freshness is not evaluated until a completed {timeframe} "
            "futures candle is available."
        ),

        # Latest market PCR: dashboard-only fields.
        # These do not replace prediction-aligned pcr_oi.
        "latest_options_pcr_oi": None,
        "latest_options_pcr_source": None,
        "latest_options_snapshot_time": None,
        "latest_options_expiry": None,
        "latest_options_call_oi": None,
        "latest_options_put_oi": None,
        "latest_options_age_minutes": None,
    }


def _add_latest_options_features(features, symbol, extracted_at):
    """
    Add the latest available FYERS aggregate PCR for dashboard display.

    This is deliberately independent of the strictly time-aligned
    prediction features. It must never overwrite pcr_oi.
    """

    snapshot = (
        OptionChainAggregateSnapshot.objects.using("options")
        .filter(
            underlying_symbol__iexact=symbol,
            expiry_date__gte=extracted_at.date(),
            observed_at__lte=extracted_at,
            source="FYERS",
            call_oi__gt=0,
            put_oi__gte=0,
        )
        .order_by("expiry_date", "-observed_at")
        .first()
    )

    if snapshot is None:
        return

    features.update({
        "latest_options_pcr_oi": (
            snapshot.put_oi / snapshot.call_oi
        ),
        "latest_options_pcr_source": "FYERS_AGGREGATE",
        "latest_options_snapshot_time": (
            snapshot.observed_at.isoformat()
        ),
        "latest_options_expiry": str(snapshot.expiry_date),
        "latest_options_call_oi": snapshot.call_oi,
        "latest_options_put_oi": snapshot.put_oi,
        "latest_options_age_minutes": round(
            (extracted_at - snapshot.observed_at).total_seconds() / 60,
            2,
        ),
    })


def extract_features(
    symbol,
    timeframe=FIVE_MINUTE_TIMEFRAME,
    limit=250,
):
    """
    Extract features from completed prediction-store aggregate candles.

    Futures and index candles are read from the aggregate table for the
    requested timeframe. No legacy-table or external-database fallback
    is used.

    Prediction-aligned options features use only snapshots observed at
    or before the selected futures candle.

    Latest market PCR is exposed separately for dashboard display.
    """

    symbol = symbol.upper().strip()

    if symbol not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported underlying symbol: {symbol}")

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}. "
            f"Choose one of: {', '.join(SUPPORTED_TIMEFRAMES)}."
        )

    events = []
    extracted_at = timezone.now()

    features = _base_features(symbol, timeframe, extracted_at)

    # Latest market PCR is dashboard-only.
    # It is not used to calculate prediction-aligned pcr_oi.
    try:
        _add_latest_options_features(
            features,
            symbol,
            extracted_at,
        )

        if features["latest_options_pcr_oi"] is not None:
            events.append(
                "Latest market PCR loaded from FYERS aggregate OI"
            )
        else:
            events.append(
                "Latest market PCR unavailable: no matching aggregate snapshot"
            )

    except Exception as exc:
        events.append(
            f"WARNING: Latest market PCR lookup failed: {exc}"
        )

    current = (
        PredictionFutureContract.objects.using(PREDICTION_DB)
        .filter(
            underlying__symbol=symbol,
            is_active=True,
            is_current=True,
        )
        .select_related("underlying")
        .order_by("expiry_date")
        .first()
    )

    if current is None:
        events.append(
            f"WARNING: No active futures contract found for {symbol}"
        )
        return {"features": features, "events": events}

    next_contract = (
        PredictionFutureContract.objects.using(PREDICTION_DB)
        .filter(
            underlying__symbol=symbol,
            is_active=True,
            is_next=True,
        )
        .select_related("underlying")
        .order_by("expiry_date")
        .first()
    )

    features.update({
        "current_contract": current.provider_symbol,
        "current_expiry": str(current.expiry_date),
        "next_contract": (
            next_contract.provider_symbol if next_contract else None
        ),
        "next_expiry": (
            str(next_contract.expiry_date) if next_contract else None
        ),
        "futures_status": "missing_candles",
        "futures_status_detail": (
            f"Current futures contract is registered; completed {timeframe} "
            "candles have not been found yet."
        ),
    })

    events.append(
        f"Current contract selected: {current.provider_symbol}"
    )

    if next_contract:
        events.append(
            f"Next contract identified: {next_contract.provider_symbol}"
        )

    candles = list(
        PredictionAggregateCandle.objects.using(PREDICTION_DB)
        .filter(
            future_contract_id=current.id,
            timeframe=timeframe,
            is_complete=True,
        )
        .order_by("-timestamp")[:limit]
    )

    candles.reverse()

    events.append(
        f"Completed {timeframe} futures candles loaded: {len(candles)}"
    )

    if not candles:
        events.append(
            f"WARNING: No completed {timeframe} futures candles found for "
            f"{symbol}; no legacy-data fallback was used"
        )
        return {"features": features, "events": events}

    closes = [float(candle.close) for candle in candles]
    latest = candles[-1]

    features.update({
        "futures_status": "available",
        "futures_status_detail": (
            f"Completed {timeframe} futures candles are available."
        ),
        "candle_time": latest.timestamp.isoformat(),
        "open": float(latest.open),
        "high": float(latest.high),
        "low": float(latest.low),
        "close": closes[-1],
        "volume": latest.volume,
        "open_interest": latest.open_interest,
        "futures_is_complete": latest.is_complete,
        "futures_age_minutes": round(
            (extracted_at - latest.timestamp).total_seconds() / 60,
            2,
        ),
        "ema_12": _ema(closes, 12),
        "ema_26": _ema(closes, 26),
        "rsi_14": _rsi(closes, 14),
        "return_pct": (
            (closes[-1] / closes[-2] - 1) * 100
            if len(closes) > 1 and closes[-2]
            else None
        ),
        "candle_count": len(candles),
    })

    if len(candles) > 1:
        previous_oi = candles[-2].open_interest

        features["futures_oi_change"] = (
            latest.open_interest - previous_oi
            if (
                latest.open_interest is not None
                and previous_oi is not None
            )
            else None
        )

    events.append(
        f"{timeframe} futures OHLC, volume, OI, EMA and RSI calculated"
    )

    index_candles = list(
        PredictionAggregateCandle.objects.using(PREDICTION_DB)
        .filter(
            instrument__symbol=symbol,
            timeframe=timeframe,
            is_complete=True,
        )
        .order_by("-timestamp")[:limit]
    )

    index_candles.reverse()

    features["index_candle_count"] = len(index_candles)
    features["index_available"] = bool(index_candles)

    if index_candles:
        latest_index = index_candles[-1]

        features.update({
            "index_candle_time": latest_index.timestamp.isoformat(),
            "index_close": float(latest_index.close),
            "index_age_minutes": round(
                (extracted_at - latest_index.timestamp).total_seconds() / 60,
                2,
            ),
        })

        events.append(
            f"Completed {timeframe} index candles loaded: "
            f"{len(index_candles)}"
        )

    else:
        events.append(
            f"WARNING: No completed {timeframe} index candles found for {symbol}"
        )

    # ---------------------------------------------------------
    # Prediction-aligned options features.
    # Strict timestamp alignment is intentionally preserved.
    # ---------------------------------------------------------

    options = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol=symbol,
        observed_at__lte=latest.timestamp,
        expiry_date__gte=latest.timestamp.date(),
    )

    expiry = options.order_by("expiry_date").values_list(
        "expiry_date",
        flat=True,
    ).first()

    if not expiry:
        features.update({
            "options_status": "missing",
            "options_status_detail": (
                "No matching unexpired option snapshots found."
            ),
        })

        events.append(
            "WARNING: No matching unexpired option snapshots"
        )

        return {"features": features, "events": events}

    latest_option_time = options.filter(
        expiry_date=expiry
    ).aggregate(value=Max("observed_at"))["value"]

    rows = list(
        options.filter(
            expiry_date=expiry,
            observed_at=latest_option_time,
        )
    )

    if not rows:
        features.update({
            "options_status": "missing",
            "options_status_detail": (
                "No option rows found for the selected snapshot."
            ),
        })

        events.append(
            "WARNING: No option rows found for the selected snapshot"
        )

        return {"features": features, "events": events}

    option_age_minutes = (
        latest.timestamp - latest_option_time
    ).total_seconds() / 60

    max_option_age_minutes = 15
    options_stale = option_age_minutes > max_option_age_minutes

    features.update({
        "options_available": True,
        "options_age_minutes": round(option_age_minutes, 2),
        "options_stale": options_stale,
        "options_max_age_minutes": max_option_age_minutes,
        "options_freshness_reference": "latest_futures_candle",
        "options_status": (
            "stale" if options_stale else "available"
        ),
        "options_status_detail": (
            f"Options snapshot is stale "
            f"(limit: {max_option_age_minutes} minutes)."
            if options_stale
            else "Options snapshot freshness is within the allowed limit."
        ),
    })

    events.append(
        f"Options snapshot age: {option_age_minutes:.1f} minutes"
    )

    if options_stale:
        events.append(
            f"WARNING: Options snapshot is stale "
            f"(limit: {max_option_age_minutes} minutes)"
        )
    else:
        events.append("Options snapshot freshness: OK")

    ce = [
        row for row in rows
        if row.option_type == "CE"
    ]

    pe = [
        row for row in rows
        if row.option_type == "PE"
    ]

    def total(items, field):
        return sum(
            (getattr(item, field) or 0)
            for item in items
        )

    ce_oi = total(ce, "open_interest")
    pe_oi = total(pe, "open_interest")

    ce_volume = total(ce, "volume")
    pe_volume = total(pe, "volume")

    # Contract-level PCR retained for comparison and fallback.
    contract_pcr_oi = (
        pe_oi / ce_oi if ce_oi else None
    )

    # Match aggregate OI to the exact selected options snapshot.
    aggregate_snapshot = (
        OptionChainAggregateSnapshot.objects.using("options")
        .filter(
            underlying_symbol__iexact=symbol,
            expiry_date=expiry,
            observed_at=latest_option_time,
            source="FYERS",
        )
        .first()
    )

    if (
        aggregate_snapshot is not None
        and aggregate_snapshot.call_oi > 0
        and aggregate_snapshot.put_oi >= 0
    ):
        pcr_oi = (
            aggregate_snapshot.put_oi
            / aggregate_snapshot.call_oi
        )
        pcr_source = "FYERS_AGGREGATE"

    else:
        pcr_oi = contract_pcr_oi
        pcr_source = "CONTRACT_FALLBACK"

    features.update({
        "option_expiry": str(expiry),
        "option_snapshot_time": latest_option_time.isoformat(),
        "option_contract_count": len(rows),

        "ce_total_oi": ce_oi,
        "pe_total_oi": pe_oi,

        "ce_total_volume": ce_volume,
        "pe_total_volume": pe_volume,

        "ce_oi_change": total(ce, "oi_change"),
        "pe_oi_change": total(pe, "oi_change"),

        # Prediction-aligned PCR. Do not replace with latest market PCR.
        "pcr_oi": pcr_oi,
        "contract_pcr_oi": contract_pcr_oi,
        "pcr_source": pcr_source,

        "pcr_volume": (
            pe_volume / ce_volume if ce_volume else None
        ),

        "ce_max_oi_wall": (
            float(
                max(
                    ce,
                    key=lambda item: item.open_interest or 0,
                ).strike_price
            )
            if ce
            else None
        ),

        "pe_max_oi_wall": (
            float(
                max(
                    pe,
                    key=lambda item: item.open_interest or 0,
                ).strike_price
            )
            if pe
            else None
        ),
    })

    iv_values = [
        float(row.implied_volatility)
        for row in rows
        if row.implied_volatility is not None
    ]

    features["average_iv"] = (
        sum(iv_values) / len(iv_values)
        if iv_values
        else None
    )

    for greek in ("delta", "gamma", "theta", "vega"):
        values = [
            float(getattr(row, greek))
            for row in rows
            if getattr(row, greek) is not None
        ]

        features[f"average_{greek}"] = (
            sum(values) / len(values)
            if values
            else None
        )

    events.append(
        f"Options loaded: {len(rows)} contracts, expiry {expiry}"
    )

    events.append(
        "Prediction-aligned PCR, OI changes, option walls, IV and Greeks calculated"
    )

    events.append(
        "Feature extraction completed; no prediction generated"
    )

    return {"features": features, "events": events}
