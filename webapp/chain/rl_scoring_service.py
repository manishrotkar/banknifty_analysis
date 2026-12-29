
"""
Read-only RL Agent scoring service.

Futures candles: default database.
Options snapshots: options database.
No live API calls, refreshes, database writes, or trade execution.

Scores are rule-based directional-strength scores, not probabilities.
Current scores are available only when the underlying component data
is recent. Historical scores are retained for context.
"""

from datetime import date, timedelta
import threading
import time
from zoneinfo import ZoneInfo

from django.db.models import Q
from django.utils import timezone

from .futures_refresh import TARGET_UNDERLYINGS
from .indicator_calculations import calculate_indicators
from .persistence_models import HistoricalCandle, MarketInstrument
from .timeframe_aggregation import TIMEFRAME_MINUTES, aggregate_candles
from options_store.models import (
    OptionChainSnapshot,
    OptionChainAggregateSnapshot,
)


IST = ZoneInfo("Asia/Kolkata")

MODES = {
    "intraday": ("1m", "5m", "15m"),
    "positional": ("15m", "1h", "1d"),
}

CONTRACT_WEIGHTS = {
    "current": 0.70,
    "next": 0.30,
    "far": 0.00,
}

CANDLE_LIMIT = 20000
TIMEFRAME_CANDLE_LIMITS = {
    "1m": 1500,
    "5m": 2500,
    "15m": 4500,
    "1h": 12000,
    "1d": 20000,
}
POSITIONING_WINDOW = 30
OPTION_TYPES = ("CE", "PE")
FRESH_MINUTES = 10
OPTIONS_FRESH_MINUTES = 20  # Matches 15-min refresh_options_data cron + 5-min buffer
_RL_DASHBOARD_CACHE: dict = {}
_RL_DASHBOARD_CACHE_LOCK = threading.Lock()
_RL_DASHBOARD_CACHE_TTL_SEC = 60.0


def _number(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iso(value):
    return value.isoformat() if value is not None else None


def _signed_score(value):
    if value is None:
        return None
    return round(max(-100.0, min(100.0, float(value))), 2)


def _average_available(values):
    valid = [float(value) for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def _score_label(score):
    if score is None:
        return "INSUFFICIENT DATA"
    if score >= 60:
        return "STRONG BULLISH"
    if score >= 25:
        return "BULLISH"
    if score > -25:
        return "MIXED / NEUTRAL"
    if score > -60:
        return "BEARISH"
    return "STRONG BEARISH"


def _age_minutes(timestamp):
    """Return the non-negative age of a timestamp in minutes."""
    if timestamp is None:
        return None

    if timezone.is_naive(timestamp):
        timestamp = timezone.make_aware(
            timestamp,
            timezone.get_current_timezone(),
        )

    now = timezone.now()
    return int((now - timestamp).total_seconds() / 60)




def _freshness(timestamp, timeframe=None, data_kind="market", mode="intraday", completion_minutes=None):
    """
    Classify stored data without confusing a closed market with missing data.

    Intraday signals require recent data from the current open session.
    Positional analysis may use a completed weekday candle from the latest
    trading session, including over weekends. Such data is for research only,
    not a live trading signal.
    """
    now = timezone.now().astimezone(IST)

    if timestamp is None:
        return {
            "timestamp": None,
            "age_minutes": None,
            "status": "NO DATA",
            "usable_for_current_signal": False,
            "usable_for_positional_analysis": False,
            "reason": "No timestamp is available.",
        }

    if timezone.is_naive(timestamp):
        timestamp = timezone.make_aware(
            timestamp,
            timezone.get_current_timezone(),
        )

    observed = timestamp.astimezone(IST)

    # For completed market candles, measure age from the bucket end,
    # not from its start. Options snapshots retain their original rule.
    freshness_time = observed
    if data_kind != "options" and completion_minutes is not None:
        freshness_time = observed + timedelta(minutes=completion_minutes)

    age = int((now - freshness_time).total_seconds() / 60)

    if age < 0:
        status = "INVALID"
        reason = "Timestamp is in the future."
        usable_current = False
        usable_positional = False
    else:
        minute_of_day = observed.hour * 60 + observed.minute
        # Some feeds timestamp the final completed candle a few minutes
        # after the official close. Allow that timestamp for stored analysis.
        timestamp_in_session = (
            observed.weekday() < 5
            and 9 * 60 + 15 <= minute_of_day <= 16 * 60
        )

        timeframe_minutes = {
            "1m": 1,
            "5m": 5,
            "15m": 15,
            "1h": 60,
            "1d": 375,
        }
        limit = (
            OPTIONS_FRESH_MINUTES if data_kind == "options"
            else timeframe_minutes.get(timeframe, 1) + 10
        )

        # Positional mode is deliberately different: a completed candle from
        # the most recent few calendar days remains useful while the market
        # is closed. It is never described as a live signal.
        positional_ok = (
            mode == "positional"
            and data_kind != "options"
            and timestamp_in_session
            and age <= 7 * 24 * 60
        )

        current_session_ok = (
            now.weekday() < 5
            and 9 * 60 + 15 <= now.hour * 60 + now.minute < 15 * 60 + 30
            and observed.date() == now.date()
            and timestamp_in_session
            and age <= limit
        )

        if positional_ok:
            status = "POSITIONAL DATA"
            reason = (
                "Latest completed weekday candle is available for positional "
                "research; this is not a live trading signal."
            )
        elif current_session_ok:
            status = "RECENT"
            reason = "Timestamp is within the current-session freshness limit."
        elif observed.weekday() >= 5:
            status = "MARKET CLOSED"
            reason = "Stored timestamp falls on a weekend and is not a market candle."
        elif not timestamp_in_session:
            status = "STALE"
            reason = "Timestamp is outside the expected trading-session window."
        elif now.weekday() >= 5:
            status = "MARKET CLOSED"
            reason = (
                "Market is closed. Positional analysis requires a valid "
                "completed weekday candle within the last seven days."
            )
        elif observed.date() != now.date():
            status = "STALE"
            reason = "Data is not from today's session for an intraday signal."
        elif age <= 45:
            status = "AGING"
            reason = "Data is older than the current-session freshness limit."
        else:
            status = "STALE"
            reason = "Data is too old for a current intraday signal."

        usable_current = current_session_ok
        usable_positional = positional_ok

    return {
        "timestamp": _iso(timestamp),
        "age_minutes": age,
        "status": status,
        "usable_for_current_signal": usable_current,
        "usable_for_positional_analysis": usable_positional,
        "reason": reason,
    }


def _freshness_usable(freshness, mode):
    """Whether freshness permits a score in the selected analysis mode."""
    if mode == "positional":
        return (
            freshness.get("usable_for_current_signal", False)
            or freshness.get("usable_for_positional_analysis", False)
        )
    return freshness.get("usable_for_current_signal", False)


def _change(current, previous):
    current = _number(current)
    previous = _number(previous)

    if current is None or previous is None:
        return {"absolute": None, "percent": None}

    absolute = current - previous
    percent = None if previous == 0 else absolute / abs(previous) * 100

    return {
        "absolute": round(absolute, 4),
        "percent": round(percent, 4) if percent is not None else None,
    }


def _allowed_timeframe(mode, timeframe):
    mode = str(mode).strip().lower()
    timeframe = str(timeframe).strip().lower()

    if mode not in MODES:
        raise ValueError("Mode must be intraday or positional.")

    if timeframe not in MODES[mode]:
        allowed = ", ".join(MODES[mode])
        raise ValueError(
            f"Timeframe {timeframe!r} is not valid for {mode} mode. "
            f"Allowed: {allowed}."
        )

    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError("Unsupported timeframe.")

    return mode, timeframe


def _supported_symbol(symbol):
    symbol = str(symbol).strip().upper()
    if symbol not in TARGET_UNDERLYINGS:
        raise ValueError(f"Unsupported symbol: {symbol}")
    return symbol


def _contract_candidates(symbol):
    """Return non-expired futures contracts with stored 1m candles."""
    today = timezone.now().astimezone(IST).date()

    candidates = (
        MarketInstrument.objects.using("default")
        .filter(
            instrument_type__iexact="FUTURE",
            expiry_date__gte=today,
        )
        .filter(
            Q(underlying_symbol__iexact=symbol)
            | Q(symbol__iexact=symbol)
        )
        .order_by("expiry_date", "pk")
    )

    result = []
    seen = set()

    for instrument in candidates:
        if instrument.pk in seen:
            continue
        seen.add(instrument.pk)

        has_candles = HistoricalCandle.objects.using("default").filter(
            instrument_id=instrument.pk,
            timeframe="1m",
        ).exists()

        if has_candles:
            result.append(instrument)

    return result


def _load_candles(instrument, timeframe):
    """Aggregate stored 1m candles for one contract only (prefers fresher isoquant_prediction if default lags)."""
    row_limit = TIMEFRAME_CANDLE_LIMITS.get(timeframe, CANDLE_LIMIT)
    rows = list(
        HistoricalCandle.objects.using("default")
        .filter(
            instrument_id=instrument.pk,
            timeframe="1m",
        )
        .values(
            "timestamp",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "volume",
            "open_interest",
        )
        .order_by("-timestamp")[:row_limit]
    )
    default_latest = rows[0]["timestamp"] if rows else None

    # If `default` DB lags behind the 5-min `isoquant_prediction` timer, seamlessly use fresher prediction 1m candles
    pred_rows = None
    try:
        need_fresh = (
            default_latest is None
            or (timezone.now() - (
                timezone.make_aware(default_latest, timezone.get_current_timezone())
                if timezone.is_naive(default_latest) else default_latest
            )).total_seconds() > 480
        )
        if need_fresh and getattr(instrument, "expiry_date", None):
            from prediction_store.models import PredictionFutureCandle1m

            und = (getattr(instrument, "underlying_symbol", None) or instrument.symbol or "").upper()
            p_qs = (
                PredictionFutureCandle1m.objects.using("prediction")
                .filter(
                    contract__underlying__symbol__iexact=und,
                    contract__expiry_date=instrument.expiry_date,
                )
                .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")
                .order_by("-timestamp")[:row_limit]
            )
            p_list = list(p_qs)
            if p_list and (default_latest is None or p_list[0]["timestamp"] > default_latest):
                pred_rows = p_list
    except Exception:
        pred_rows = None

    if pred_rows is not None:
        pred_rows.reverse()
        raw = [
            {
                "timestamp": row["timestamp"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": row["volume"],
                "open_interest": row["open_interest"],
            }
            for row in pred_rows
        ]
    else:
        rows.reverse()
        raw = [
            {
                "timestamp": row["timestamp"],
                "open": float(row["open_price"]),
                "high": float(row["high_price"]),
                "low": float(row["low_price"]),
                "close": float(row["close_price"]),
                "volume": row["volume"],
                "open_interest": row["open_interest"],
            }
            for row in rows
        ]

    if not raw:
        return []

    bars = aggregate_candles(raw, timeframe)

    # Do not calculate signals using incomplete bars.
    return [bar for bar in bars if bar.get("complete")]


def _classify_positioning(previous, latest):
    """Classify price/OI behaviour; this is not actual trader-side ownership."""
    price_change = _number(latest.get("close")) - _number(
        previous.get("close")
    ) if _number(latest.get("close")) is not None and (
        _number(previous.get("close")) is not None
    ) else None

    oi_change = _change(
        latest.get("open_interest"),
        previous.get("open_interest"),
    )["absolute"]

    if price_change is None or oi_change is None:
        return "INSUFFICIENT DATA", None

    if price_change > 0 and oi_change > 0:
        return "LONG BUILDUP", 70
    if price_change < 0 and oi_change > 0:
        return "SHORT BUILDUP", -70
    if price_change > 0 and oi_change < 0:
        return "SHORT COVERING", 40
    if price_change < 0 and oi_change < 0:
        return "LONG UNWINDING", -40

    return "NEUTRAL / MIXED", 0


def _positioning_distribution(bars):
    """Percentages of the four price/OI patterns over completed bars."""
    window = bars[-(POSITIONING_WINDOW + 1):]
    counts = {
        "long_buildup": 0,
        "short_buildup": 0,
        "short_covering": 0,
        "long_unwinding": 0,
        "neutral_or_unclassified": 0,
    }

    for previous, latest in zip(window, window[1:]):
        label, _ = _classify_positioning(previous, latest)

        mapping = {
            "LONG BUILDUP": "long_buildup",
            "SHORT BUILDUP": "short_buildup",
            "SHORT COVERING": "short_covering",
            "LONG UNWINDING": "long_unwinding",
        }
        counts[mapping.get(label, "neutral_or_unclassified")] += 1

    total = sum(counts.values())

    percentages = {
        key: round(value / total * 100, 2) if total else None
        for key, value in counts.items()
    }

    return {
        "window_transitions": total,
        "counts": counts,
        "percentages": percentages,
        "long_buildup_percent": percentages["long_buildup"],
        "short_buildup_percent": percentages["short_buildup"],
        "short_covering_percent": percentages["short_covering"],
        "long_unwinding_percent": percentages["long_unwinding"],
        "note": (
            "These are price/OI pattern percentages, not the actual "
            "percentage of traders or market-wide positions that are long "
            "or short."
        ),
    }


def _futures_contract_signal(symbol, instrument, timeframe, bars=None, mode="intraday"):
    if bars is None:
        bars = _load_candles(instrument, timeframe)

    expiry = (
        instrument.expiry_date.isoformat()
        if instrument.expiry_date else None
    )

    base = {
        "symbol": symbol,
        "instrument_id": instrument.pk,
        "contract_symbol": instrument.provider_symbol or instrument.symbol,
        "expiry_date": expiry,
        "timeframe": timeframe,
        "available_bars": len(bars),
    }

    if len(bars) < 2:
        return {
            **base,
            "status": "INSUFFICIENT DATA",
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "buildup": "INSUFFICIENT DATA",
            "positioning": _positioning_distribution(bars),
            "warnings": ["At least two completed candles are required."],
        }

    previous, latest = bars[-2], bars[-1]
    buildup, raw_score = _classify_positioning(previous, latest)
    freshness = _freshness(
        latest["timestamp"], timeframe=timeframe, mode=mode,
        completion_minutes=latest.get("expected_minutes"),
    )
    distribution = _positioning_distribution(bars)

    warnings = []
    if not _freshness_usable(freshness, mode):
        warnings.append("Futures data is stale or aging; not a current signal.")
    elif mode == "positional" and not freshness["usable_for_current_signal"]:
        warnings.append("Using the latest completed session for positional research; not a live signal.")

    return {
        **base,
        "status": "OK",
        "score": raw_score if _freshness_usable(freshness, mode) else None,
        "historical_score": raw_score,
        "label": _score_label(raw_score),
        "buildup": buildup,
        "close": latest["close"],
        "volume": latest.get("volume"),
        "open_interest": latest.get("open_interest"),
        "price_change": _change(latest["close"], previous["close"]),
        "oi_change": _change(
            latest.get("open_interest"), previous.get("open_interest")
        ),
        "volume_change": _change(
            latest.get("volume"), previous.get("volume")
        ),
        "positioning": distribution,
        "freshness": freshness,
        "warnings": warnings,
    }


def _technical_for_contract(symbol, instrument, timeframe, bars=None, mode="intraday"):
    if bars is None:
        bars = _load_candles(instrument, timeframe)

    base = {
        "symbol": symbol,
        "instrument_id": instrument.pk,
        "contract_symbol": instrument.provider_symbol or instrument.symbol,
        "expiry_date": (
            instrument.expiry_date.isoformat()
            if instrument.expiry_date else None
        ),
        "timeframe": timeframe,
        "available_bars": len(bars),
    }

    if not bars:
        return {
            **base,
            "status": "INSUFFICIENT DATA",
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "warnings": ["No completed candles are available."],
        }

    # Calculate each indicator independently. EMA50 may be unavailable
    # while RSI14 and shorter-period indicators are already calculable.
    enriched = calculate_indicators(bars)
    latest = enriched[-1]
    close = _number(latest.get("close"))
    ema9 = _number(latest.get("ema9"))
    ema21 = _number(latest.get("ema21"))
    ema50 = _number(latest.get("ema50"))
    rsi = _number(latest.get("rsi14"))
    st_direction = latest.get("supertrend_direction")

    parts = []

    if None not in (ema9, ema21, ema50):
        parts.append(1 if ema9 > ema21 > ema50 else (
            -1 if ema9 < ema21 < ema50 else 0
        ))

    if rsi is not None:
        parts.append(1 if rsi >= 55 else (-1 if rsi <= 45 else 0))

    if st_direction == "UP":
        parts.append(1)
    elif st_direction == "DOWN":
        parts.append(-1)

    raw_score = (
        sum(parts) / len(parts) * 100 if parts else None
    )
    freshness = _freshness(
        latest["timestamp"], timeframe=timeframe, mode=mode,
        completion_minutes=latest.get("expected_minutes"),
    )
    warnings = []

    if ema9 is None:
        warnings.append("EMA9 is unavailable; more completed candles are needed.")
    if ema21 is None:
        warnings.append("EMA21 is unavailable; more completed candles are needed.")
    if ema50 is None:
        warnings.append("EMA50 is unavailable; more completed candles are needed.")
    if rsi is None:
        warnings.append("RSI14 is unavailable; at least 15 completed closes are needed.")

    if not _freshness_usable(freshness, mode):
        warnings.append("Technical data is stale or aging; not a current signal.")
    elif mode == "positional" and not freshness["usable_for_current_signal"]:
        warnings.append("Using the latest completed session for positional research; not a live signal.")

    recent = enriched[-30:]

    return {
        **base,
        "status": "OK" if raw_score is not None else "INSUFFICIENT DATA",
        "score": raw_score if _freshness_usable(freshness, mode) else None,
        "historical_score": raw_score,
        "label": _score_label(raw_score),
        "close": close,
        "ema9": ema9,
        "ema21": ema21,
        "ema50": ema50,
        "rsi14": rsi,
        "supertrend": latest.get("supertrend"),
        "supertrend_direction": st_direction,
        "atr10": latest.get("atr10"),
        "support": min(row["low"] for row in recent) if recent else None,
        "resistance": max(row["high"] for row in recent) if recent else None,
        "freshness": freshness,
        "warnings": warnings,
    }


def _options_signal(symbol):
    """Analyse current and next unexpired option expiries independently.

    The PCR signal is based exclusively on the current expiry.
    Next expiry is displayed for comparison and does not affect that score.
    """
    base = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol__iexact=symbol
    )

    today = timezone.now().astimezone(IST).date()
    expiry_dates = list(
        base.filter(expiry_date__gte=today)
        .order_by("expiry_date")
        .values_list("expiry_date", flat=True)
        .distinct()[:2]
    )

    all_expiries = list(
        base.order_by("expiry_date")
        .values_list("expiry_date", flat=True)
        .distinct()
    )
    expired_expiries = [d.isoformat() for d in all_expiries if d < today]

    if not expiry_dates:
        return {
            "symbol": symbol,
            "status": "NO DATA",
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "contracts": [],
            "atm_window": [],
            "available_expiries": [],
            "expired_expiries": expired_expiries,
            "current_expiry": None,
            "next_expiry": None,
            "expiry_weights": {"current": 0.80, "next": 0.20},
            "warnings": ["No unexpired option-chain snapshots found."],
        }

    def analyse_expiry(expiry_date):
        expiry_qs = base.filter(expiry_date=expiry_date)
        latest = expiry_qs.order_by("-observed_at").first()

        if latest is None:
            return None

        latest_time = latest.observed_at
        latest_rows = list(
            expiry_qs.filter(observed_at=latest_time)
            .order_by("strike_price", "option_type")
        )

        previous_time = (
            expiry_qs.filter(observed_at__lt=latest_time)
            .order_by("-observed_at")
            .values_list("observed_at", flat=True)
            .first()
        )

        previous_rows = []
        if previous_time is not None:
            previous_rows = list(
                expiry_qs.filter(observed_at=previous_time)
                .order_by("strike_price", "option_type")
            )

        previous_by_key = {
            (row.strike_price, row.option_type): row
            for row in previous_rows
        }

        contracts = []
        for row in latest_rows:
            previous = previous_by_key.get(
                (row.strike_price, row.option_type)
            )

            def val(field, obj=row):
                return _number(getattr(obj, field, None)) if obj else None

            same_day_previous = (
                previous is not None
                and previous.observed_at.date() == row.observed_at.date()
            )

            contracts.append({
                "strike": val("strike_price"),
                "option_type": row.option_type,
                "last_price": val("last_price"),
                "bid_price": val("bid_price"),
                "ask_price": val("ask_price"),
                "price_change": _change(
                    val("last_price"),
                    val("last_price", previous) if previous else None,
                ),
                "open_interest": val("open_interest"),
                "oi_change": _change(
                    val("open_interest"),
                    val("open_interest", previous) if previous else None,
                ),
                "volume": val("volume"),
                "volume_change": (
                    _change(
                        val("volume"),
                        val("volume", previous),
                    )
                    if same_day_previous
                    else {"absolute": None, "percent": None}
                ),
                "implied_volatility": val("implied_volatility"),
                "delta": val("delta"),
                "gamma": val("gamma"),
                "theta": val("theta"),
                "vega": val("vega"),
            })

        calls = [c for c in contracts if c["option_type"] == "CE"]
        puts = [c for c in contracts if c["option_type"] == "PE"]

        def total(items, field):
            return sum((item.get(field) or 0) for item in items)

        call_oi = total(calls, "open_interest")
        put_oi = total(puts, "open_interest")
        call_volume = total(calls, "volume")
        put_volume = total(puts, "volume")

      
        # Contract-level PCR retained for comparison and fallback.
        contract_pcr_oi = put_oi / call_oi if call_oi > 0 else None

        # Retrieve FYERS aggregate OI for the exact contract snapshot.
        aggregate_snapshot = (
            OptionChainAggregateSnapshot.objects.using("options")
            .filter(
                underlying_symbol__iexact=symbol,
                expiry_date=expiry_date,
                observed_at=latest_time,
                source="FYERS",
            )
            .first()
        )

        if (
            aggregate_snapshot is not None
            and aggregate_snapshot.call_oi > 0
            and aggregate_snapshot.put_oi >= 0
        ):
            pcr_oi = aggregate_snapshot.put_oi / aggregate_snapshot.call_oi
            pcr_source = "FYERS_AGGREGATE"
        else:
            pcr_oi = contract_pcr_oi
            pcr_source = "CONTRACT_FALLBACK"

        pcr_volume = put_volume / call_volume if call_volume > 0 else None


        spot = _number(latest.underlying_price)
        strikes = sorted({
            c["strike"] for c in contracts if c["strike"] is not None
        })
        atm = (
            min(strikes, key=lambda strike: abs(strike - spot))
            if strikes and spot is not None else None
        )

        atm_window = []
        if atm is not None:
            atm_index = strikes.index(atm)
            selected = set(strikes[max(0, atm_index - 5):atm_index + 6])
            atm_window = [
                c for c in contracts if c["strike"] in selected
            ]

        # User-defined PCR interpretation. Applied to this expiry only.
        if pcr_oi is None:
            raw_score = None
            pcr_signal = "INSUFFICIENT DATA"
        elif pcr_oi < 0.70:
            raw_score = 50
            pcr_signal = "OVERSOLD - POTENTIAL BULLISH REVERSAL"
        elif pcr_oi < 0.90:
            raw_score = -35
            pcr_signal = "BEARISH"
        elif pcr_oi <= 1.10:
            raw_score = 0
            pcr_signal = "NEUTRAL"
        elif pcr_oi <= 1.30:
            raw_score = 35
            pcr_signal = "STRONG BULLISH"
        else:
            raw_score = -50
            pcr_signal = "OVERBOUGHT - POTENTIAL BEARISH REVERSAL"

        freshness = _freshness(latest_time, data_kind="options")
        warnings = []

        if not freshness["usable_for_current_signal"]:
            warnings.append(
                "Options snapshot is stale or aging; not a current signal."
            )
        if previous_time is None:
            warnings.append(
                "No previous snapshot is available for comparison."
            )
        if len(strikes) < 11:
            warnings.append("Fewer than 11 distinct strikes are available.")
        if not any((c["open_interest"] or 0) > 0 for c in contracts):
            warnings.append("All reported option OI values are zero.")

        oi_change = {
            "call": sum(
                (c["oi_change"]["absolute"] or 0) for c in calls
            ),
            "put": sum(
                (c["oi_change"]["absolute"] or 0) for c in puts
            ),
        }
        volume_change = {
            "call": sum(
                (c["volume_change"]["absolute"] or 0) for c in calls
            ),
            "put": sum(
                (c["volume_change"]["absolute"] or 0) for c in puts
            ),
        }

        iv_items = [
            c for c in contracts
            if c["implied_volatility"] is not None
            and (c["open_interest"] or 0) > 0
        ]
        iv_oi = sum(c["open_interest"] for c in iv_items)
        weighted_iv = (
            sum(
                c["implied_volatility"] * c["open_interest"]
                for c in iv_items
            ) / iv_oi
            if iv_oi else None
        )

        return {
            "status": "OK" if contracts else "NO DATA",
            "expiry_date": expiry_date.isoformat(),
            "score": (
                raw_score
                if freshness["usable_for_current_signal"] else None
            ),
            "historical_score": raw_score,
            "label": _score_label(raw_score),
            "pcr_signal": pcr_signal,
            "pcr_oi": round(pcr_oi, 4) if pcr_oi is not None else None,
            "contract_pcr_oi": (
                round(contract_pcr_oi, 4)
                if contract_pcr_oi is not None else None
                ),
            "pcr_source": pcr_source,
            "pcr_volume": (
                round(pcr_volume, 4) if pcr_volume is not None else None
            ),
            "underlying_price": spot,
            "atm_strike": atm,
            "call_open_interest": call_oi,
            "put_open_interest": put_oi,
            "call_volume": call_volume,
            "put_volume": put_volume,
            "call_oi_change": oi_change["call"],
            "put_oi_change": oi_change["put"],
            "call_volume_change": volume_change["call"],
            "put_volume_change": volume_change["put"],
            "weighted_implied_volatility": (
                round(weighted_iv, 4) if weighted_iv is not None else None
            ),
            "snapshot_contract_count": len(contracts),
            "call_contract_count": len(calls),
            "put_contract_count": len(puts),
            "latest_snapshot": _iso(latest_time),
            "freshness": freshness,
            "contracts": contracts,
            "atm_window": atm_window,
            "warnings": warnings,
        }

    current = analyse_expiry(expiry_dates[0])
    next_expiry = (
        analyse_expiry(expiry_dates[1]) if len(expiry_dates) > 1 else None
    )

    if current is None:
        return {
            "symbol": symbol,
            "status": "NO DATA",
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "contracts": [],
            "atm_window": [],
            "available_expiries": [d.isoformat() for d in expiry_dates],
            "expired_expiries": expired_expiries,
            "current_expiry": None,
            "next_expiry": next_expiry,
            "expiry_weights": {"current": 0.80, "next": 0.20},
            "warnings": ["No snapshot found for the nearest unexpired expiry."],
        }

    # Legacy top-level fields are retained for existing dashboard consumers.
    return {
        "symbol": symbol,
        "status": current["status"],
        "score": current["score"],
        "historical_score": current["historical_score"],
        "label": current["label"],
        "expiry_date": current["expiry_date"],
        "latest_snapshot": current["latest_snapshot"],
        "freshness": current["freshness"],
        "underlying_price": current["underlying_price"],
        "atm_strike": current["atm_strike"],
        "call_open_interest": current["call_open_interest"],
        "put_open_interest": current["put_open_interest"],
        "pcr_oi": current["pcr_oi"],
        "contract_pcr_oi": current["contract_pcr_oi"],
        "pcr_source": current["pcr_source"],
        "call_volume": current["call_volume"],
        "put_volume": current["put_volume"],
        "pcr_volume": current["pcr_volume"],
        "contracts": current["contracts"],
        "atm_window": current["atm_window"],
        "available_expiries": [d.isoformat() for d in expiry_dates],
        "expired_expiries": expired_expiries,
        "current_expiry": current,
        "next_expiry": next_expiry,
        "expiry_weights": {"current": 0.80, "next": 0.20},
        "weight_coverage_percent": 80.0 if current["score"] is not None else 0.0,
        "historical_weight_coverage_percent": (
            80.0 if current["historical_score"] is not None else 0.0
        ),
        "warnings": current["warnings"],
    }
def _reversal_signal(futures, technical):
    """Heuristic reversal alert incorporating RSI; not a probability."""
    f_score = futures.get("score")
    t_score = technical.get("score")
    rsi = _number(technical.get("rsi14"))

    warnings = [
        "Heuristic alert only; not a probability or trading instruction."
    ]

    if f_score is None or t_score is None or rsi is None:
        return {
            "status": "INSUFFICIENT DATA",
            "score": None,
            "label": "INSUFFICIENT DATA",
            "rsi14": rsi,
            "warnings": warnings + [
                "Fresh futures, technical and RSI data are required."
            ],
        }

    if f_score <= -40 and t_score >= 25 and rsi <= 20:
        score, label = 50, "POSSIBLE BULLISH REVERSAL"
    elif f_score >= 40 and t_score <= -25 and rsi >= 80:
        score, label = -50, "POSSIBLE BEARISH REVERSAL"
    elif rsi >= 80:
        score, label = 0, "OVERBOUGHT CONDITION - CONFIRMATION NEEDED"
    elif rsi <= 20:
        score, label = 0, "OVERSOLD CONDITION - CONFIRMATION NEEDED"
    else:
        score, label = 0, "NO CLEAR REVERSAL SETUP"

    return {
        "status": "OK",
        "score": score,
        "label": label,
        "rsi14": rsi,
        "warnings": warnings,
    }


def _contract_role(index):
    return ("current", "next", "far")[index]


def get_symbol_analysis(symbol, mode="intraday", timeframe="1m"):
    """Analyse one underlying in the selected mode and timeframe."""
    symbol = _supported_symbol(symbol)
    mode, timeframe = _allowed_timeframe(mode, timeframe)

    instruments = _contract_candidates(symbol)
    contract_analyses = []

    for index, instrument in enumerate(instruments[:3]):
        role = _contract_role(index)

        # Load this contract's candles once and share them between the
        # futures and technical calculations. This preserves the same bars,
        # aggregation, indicator formulas and freshness rules while avoiding
        # a duplicate database read and candle aggregation per contract.
        bars = _load_candles(instrument, timeframe)
        futures = _futures_contract_signal(
            symbol, instrument, timeframe, bars=bars, mode=mode
        )
        technical = _technical_for_contract(
            symbol, instrument, timeframe, bars=bars, mode=mode
        )

        raw_components = [
            futures.get("historical_score"),
            technical.get("historical_score"),
        ]
        historical_contract_score = _average_available(raw_components)

        current_components = [
            futures.get("score"),
            technical.get("score"),
        ]
        current_contract_score = _average_available(current_components)

        contract_analyses.append({
            "role": role,
            "weight": CONTRACT_WEIGHTS[role],
            "instrument": {
                "id": instrument.pk,
                "symbol": instrument.provider_symbol or instrument.symbol,
                "expiry_date": (
                    instrument.expiry_date.isoformat()
                    if instrument.expiry_date else None
                ),
            },
            "futures": futures,
            "technical": technical,
            "historical_score": _signed_score(historical_contract_score),
            "score": _signed_score(current_contract_score),
            "label": _score_label(current_contract_score),
        })

    if not contract_analyses:
        no_contract = {
            "status": "NO DATA",
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "warnings": ["No non-expired futures contracts with stored candles."],
        }
        futures = dict(no_contract)
        technical = dict(no_contract)
        positional = {
            "contracts": [],
            "score": None,
            "historical_score": None,
            "label": "INSUFFICIENT DATA",
            "warnings": no_contract["warnings"],
        }
    elif mode == "intraday":
        current = contract_analyses[0]
        futures = current["futures"]
        technical = current["technical"]
        positional = {
            "contracts": contract_analyses,
            "score": current["score"],
            "historical_score": current["historical_score"],
            "label": current["label"],
            "warnings": [],
        }
    else:
        futures = contract_analyses[0]["futures"]
        technical = contract_analyses[0]["technical"]

        weighted_current = []
        weighted_historical = []
        current_weight_coverage = 0.0
        historical_weight_coverage = 0.0
        warnings = []

        for item in contract_analyses:
            role = item["role"]
            weight = CONTRACT_WEIGHTS[role]

            # Zero-weight contracts are displayed for reference only.
            if weight <= 0:
                continue

            if item["score"] is not None:
                weighted_current.append(item["score"] * weight)
                current_weight_coverage += weight
            else:
                warnings.append(
                    f"{role.title()} contract has no fresh usable score; "
                    f"its {weight:.0%} weight is not redistributed."
                )

            if item["historical_score"] is not None:
                weighted_historical.append(
                    item["historical_score"] * weight
                )
                historical_weight_coverage += weight

        # Keep the configured weights on the original 100-point scale.
        # Missing contracts contribute no score; their weights are not
        # silently transferred to another expiry.
        current_score = (
            sum(weighted_current)
            if current_weight_coverage > 0 else None
        )
        historical_score = (
            sum(weighted_historical)
            if historical_weight_coverage > 0 else None
        )

        positional = {
            "contracts": contract_analyses,
            "score": _signed_score(current_score),
            "historical_score": _signed_score(historical_score),
            "label": _score_label(current_score),
            "weights": CONTRACT_WEIGHTS.copy(),
            "weight_coverage_percent": round(
                current_weight_coverage * 100, 1
            ),
            "historical_weight_coverage_percent": round(
                historical_weight_coverage * 100, 1
            ),
            "warnings": warnings,
        }

    options = _options_signal(symbol)
    reversal = _reversal_signal(futures, technical)

    # Reversal is deliberately excluded from the directional score.
    current_score = _average_available([
        positional.get("score"),
        options.get("score"),
    ])
    historical_score = _average_available([
        positional.get("historical_score"),
        options.get("historical_score"),
    ])

    warnings = []
    for section in (futures, technical, options, reversal, positional):
        warnings.extend(section.get("warnings", []))

    return {
        "symbol": symbol,
        "mode": mode,
        "timeframe": timeframe,
        "score": _signed_score(current_score),
        "historical_score": _signed_score(historical_score),
        "label": _score_label(current_score),
        "components": {
            "futures": futures,
            "options": options,
            "technical": technical,
            "reversal": reversal,
            "contracts": positional,
        },
        "warnings": list(dict.fromkeys(warnings)),
    }


def get_rl_dashboard_data(
    selected_symbol="SBIN",
    mode="intraday",
    timeframe=None,
):
    """Read-only data for overall market and BANKNIFTY/stock pair."""
    selected_symbol = str(selected_symbol).strip().upper()
    if selected_symbol not in TARGET_UNDERLYINGS:
        selected_symbol = "SBIN"

    mode = str(mode).strip().lower()
    if mode not in MODES:
        mode = "intraday"

    if timeframe is None:
        timeframe = "1m" if mode == "intraday" else "15m"

    mode, timeframe = _allowed_timeframe(mode, timeframe)

    cache_key = (mode, timeframe)
    now_t = time.monotonic()
    analyses = None
    with _RL_DASHBOARD_CACHE_LOCK:
        cached = _RL_DASHBOARD_CACHE.get(cache_key)
        if cached and (now_t - cached[0]) <= _RL_DASHBOARD_CACHE_TTL_SEC:
            analyses = cached[1]

    if analyses is None:
        analyses = {
            symbol: get_symbol_analysis(symbol, mode, timeframe)
            for symbol in TARGET_UNDERLYINGS
        }
        with _RL_DASHBOARD_CACHE_LOCK:
            _RL_DASHBOARD_CACHE[cache_key] = (time.monotonic(), analyses)

    scores = [analyses[symbol]["score"] for symbol in TARGET_UNDERLYINGS]
    overall_score = _average_available(scores)

    pair_scores = [
        analyses["BANKNIFTY"]["score"],
        analyses[selected_symbol]["score"],
    ]
    pair_score = _average_available(pair_scores)

    available_count = sum(score is not None for score in scores)

    return {
        "generated_at": timezone.now().astimezone(IST).isoformat(),
        "mode": mode,
        "timeframe": timeframe,
        "available_timeframes": list(MODES[mode]),
        "symbols": list(TARGET_UNDERLYINGS),
        "selected_symbol": selected_symbol,
        "analyses": analyses,
        "overall": {
            "score": _signed_score(overall_score),
            "label": _score_label(overall_score),
            "available_symbols": available_count,
            "total_symbols": len(TARGET_UNDERLYINGS),
            "coverage_percent": round(
                available_count / len(TARGET_UNDERLYINGS) * 100, 1
            ),
            "complete": available_count == len(TARGET_UNDERLYINGS),
        },
        "selected_pair": {
            "symbols": ["BANKNIFTY", selected_symbol],
            "score": _signed_score(pair_score),
            "label": _score_label(pair_score),
            "complete": all(
                analyses[symbol]["score"] is not None
                for symbol in ("BANKNIFTY", selected_symbol)
            ),
        },
        "score_note": (
            "Rule-based directional strength, not a calibrated probability. "
            "Current scores use only fresh components; historical scores "
            "are shown separately for context. Validate historically."
        ),
    }
