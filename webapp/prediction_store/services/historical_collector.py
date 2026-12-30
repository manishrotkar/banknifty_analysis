
"""Chunked FYERS historical collection for the prediction database."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Callable
from zoneinfo import ZoneInfo

from isoquant.fyers_candle_adapter import adapt_fyers_candles
from prediction_store.services.candle_persistence import (
    persist_prediction_candles,
)


IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")

# Preserve the existing default.
RESOLUTION = "5"
CHUNK_DAYS = 30

SESSION_OPEN = time(9, 15)
INDEX_SESSION_CLOSE = time(15, 30)
FUTURES_SESSION_CLOSE = time(15, 40)
MUHURAT_SESSION_DATE = date(2026, 11, 8)


def normalize_timeframe(timeframe: str) -> str:
    """Normalize supported candle timeframe values."""

    value = str(timeframe).strip().lower()

    if value in {"1", "1m"}:
        return "1m"

    if value in {"5", "5m"}:
        return "5m"

    raise ValueError("Supported timeframes are 1m and 5m")


def timeframe_minutes(timeframe: str) -> int:
    """Return the candle interval in minutes."""

    return 1 if normalize_timeframe(timeframe) == "1m" else 5


def fyers_resolution(timeframe: str) -> str:
    """Return the resolution value expected by FYERS."""

    return "1" if normalize_timeframe(timeframe) == "1m" else "5"


@dataclass(frozen=True)
class HistoricalCollectionReport:
    stream_type: str
    provider_symbol: str
    requested_from: date
    requested_to: date
    chunks_requested: int
    candles_received: int
    inserted: int
    updated: int
    skipped: int
    rejected_out_of_session: int
    first_candle_at: datetime | None
    last_candle_at: datetime | None
    candidate_missing_count: int
    candidate_missing_timestamps: tuple[datetime, ...]
    rejected_invalid_count: int = 0
    rejected_invalid_details: tuple[dict[str, Any], ...] = ()


def date_chunks(
    start_date: date,
    end_date: date,
    chunk_days: int = CHUNK_DAYS,
):
    """Yield non-overlapping inclusive date ranges."""

    if end_date < start_date:
        raise ValueError("end_date cannot be earlier than start_date")

    if chunk_days < 1:
        raise ValueError("chunk_days must be positive")

    current = start_date

    while current <= end_date:
        chunk_end = min(
            current + timedelta(days=chunk_days - 1),
            end_date,
        )

        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def is_session_candle(
    timestamp: datetime,
    stream_type: str,
    timeframe: str = "5m",
) -> bool:
    """Check a candle opening timestamp against NSE session hours."""

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if stream_type == "index" and timeframe == "1m":
        raise ValueError(
            "Index cash-market 1-minute collection is disabled. "
            "Use futures contracts for 1-minute collection."
        )

    if timestamp.tzinfo is None:
        raise ValueError("Candle timestamp must be timezone-aware")

    timeframe = normalize_timeframe(timeframe)
    interval = timeframe_minutes(timeframe)

    local = timestamp.astimezone(IST)

    # NSE Muhurat Trading 2026: Sunday, 8 November.
    # Regular sessions remain Monday-Friday.
    muhurat_date = date(2026, 11, 8)
    is_muhurat = local.date() == muhurat_date

    if local.weekday() >= 5 and not is_muhurat:
        return False

    session_open = time(14, 20) if is_muhurat else SESSION_OPEN
    close_time = (
        INDEX_SESSION_CLOSE if stream_type == "index"
        else FUTURES_SESSION_CLOSE
    )
    if is_muhurat:
        close_time = time(15, 30) if stream_type == "index" else time(15, 40)

    candle_time = local.time().replace(tzinfo=None)

    if candle_time < session_open or candle_time >= close_time:
        return False

    elapsed_minutes = (
        local.hour * 60 + local.minute
        - (session_open.hour * 60 + session_open.minute)
    )

    return (
        elapsed_minutes % interval == 0
        and local.second == 0
        and local.microsecond == 0
    )


def expected_session_timestamps(
    trading_date: date,
    stream_type: str,
    timeframe: str = "5m",
) -> list[datetime]:
    """Build the expected candle-opening timestamps for a regular or Muhurat session."""

    timeframe = normalize_timeframe(timeframe)

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if stream_type == "index" and timeframe == "1m":
        raise ValueError("Index 1-minute collection is disabled")

    is_muhurat = trading_date == date(2026, 11, 8)

    if trading_date.weekday() >= 5 and not is_muhurat:
        return []

    session_open = time(14, 20) if is_muhurat else SESSION_OPEN
    session_close = (
        time(15, 30) if stream_type == "index"
        else time(15, 40)
    )
    interval = timeframe_minutes(timeframe)

    current = datetime.combine(trading_date, session_open, tzinfo=IST)
    end = datetime.combine(trading_date, session_close, tzinfo=IST)
    result = []

    while current < end:
        result.append(current)
        current += timedelta(minutes=interval)

    return result


def validate_completed_session_coverage(
    timestamps: list[datetime],
    stream_type: str,
    timeframe: str,
    now: datetime,
    provider_symbol: str,
    accounted_invalid_timestamps: set[datetime] | None = None,
) -> None:
    """Reject incomplete sessions for dates whose market session has ended."""

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    by_date = defaultdict(set)
    for timestamp in timestamps:
        by_date[timestamp.astimezone(IST).date()].add(
            timestamp.astimezone(IST)
        )

    now_local = now.astimezone(IST)

    for trading_date, actual in by_date.items():
        expected = expected_session_timestamps(
            trading_date, stream_type, timeframe
        )
        if not expected:
            continue

        session_close = expected[-1] + timedelta(
            minutes=timeframe_minutes(timeframe)
        )
        if now_local < session_close:
            continue

        accounted = {
            ts.astimezone(IST)
            for ts in (accounted_invalid_timestamps or ())
        }
        missing = sorted(set(expected) - actual - accounted)
        unexpected = sorted(actual - set(expected))

        if missing or unexpected:
            raise RuntimeError(
                f"Incomplete session for {provider_symbol} on {trading_date}: "
                f"received {len(actual)}/{len(expected)} candles; "
                f"missing={len(missing)}, unexpected={len(unexpected)}. "
                f"First missing={missing[:5]}"
            )


def find_candidate_missing_candles(
    timestamps: list[datetime],
    stream_type: str,
    timeframe: str = "5m",
) -> list[datetime]:
    """Find possible missing candles between returned candles.

    Only dates with returned candles are examined. Leading and trailing
    intervals are excluded because API responses may be partial.

    Returned timestamps are candidates, not proof of missing trades.
    """

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    timeframe = normalize_timeframe(timeframe)
    interval = timeframe_minutes(timeframe)

    by_date = defaultdict(set)

    for timestamp in timestamps:
        if timestamp.tzinfo is None:
            raise ValueError("Candle timestamp must be timezone-aware")

        if not is_session_candle(timestamp, stream_type, timeframe):
            raise ValueError("All timestamps must be valid session candles")

        local = timestamp.astimezone(IST)
        by_date[local.date()].add(timestamp)

    missing = []

    for trading_date, day_timestamps in by_date.items():
        ordered = sorted(day_timestamps)

        for previous, following in zip(ordered, ordered[1:]):
            candidate = previous + timedelta(minutes=interval)

            while candidate < following:
                missing.append(candidate)
                candidate += timedelta(minutes=interval)

    return sorted(missing)


def candle_is_complete(
    timestamp: datetime,
    stream_type: str,
    now: datetime,
    timeframe: str = "5m",
) -> bool:
    """Determine whether the complete candle interval has elapsed."""

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if timestamp.tzinfo is None:
        raise ValueError("Candle timestamp must be timezone-aware")

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    interval = timeframe_minutes(timeframe)

    local = timestamp.astimezone(IST)
    is_muhurat = local.date() == date(2026, 11, 8)
    close_time = (
        time(15, 30) if stream_type == "index"
        else time(15, 40)
    ) if is_muhurat else (
        INDEX_SESSION_CLOSE if stream_type == "index"
        else FUTURES_SESSION_CLOSE
    )
    candle_end = timestamp + timedelta(minutes=interval)

    if local.date() < now.astimezone(IST).date():
        return True

    session_end = datetime.combine(
        local.date(),
        close_time,
        tzinfo=IST,
    )

    if candle_end.astimezone(IST) > session_end:
        return False

    return candle_end <= now


def collect_historical_stream(
    client: Any,
    *,
    stream_type: str,
    provider_symbol: str,
    start_date: date,
    end_date: date,
    now: datetime | None = None,
    chunk_days: int = CHUNK_DAYS,
    persist_fn: Callable = persist_prediction_candles,
    checkpoint_service: Any = None,
    timeframe: str = "5m",
    cont_flag: str | None = None,
    checkpoint_key: str | None = None,
    allow_empty_leading_chunks: bool = False,
    strict_session_coverage: bool = True,
) -> HistoricalCollectionReport:
    """Collect one index or one specific futures contract.

    Default behavior remains 5-minute collection.

    For futures, timeframe="1m" requests FYERS resolution 1 and
    persists to PredictionFutureCandle1m through the persistence service.

    Index cash-market 1-minute collection is disabled.
    One-minute collection is supported for futures contracts only.

    The client and persistence function are injectable for isolated tests.
    """

    stream_type = stream_type.strip().lower()
    provider_symbol = provider_symbol.strip()
    timeframe = normalize_timeframe(timeframe)

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if not provider_symbol:
        raise ValueError("provider_symbol is required")

    if end_date < start_date:
        raise ValueError("end_date cannot be earlier than start_date")

    if chunk_days < 1:
        raise ValueError("chunk_days must be positive")

    if now is None:
        now = datetime.now(tz=IST)
    elif now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    # Keep 5-minute checkpoint keys unchanged.
    # One-minute streams get independent checkpoint keys.
    stream_key = None

    if checkpoint_service is not None:
        if checkpoint_key:
            stream_key = checkpoint_key
        elif timeframe == "1m":
            stream_key = checkpoint_service.make_stream_key(
                stream_type,
                provider_symbol,
                timeframe="1m",
            )
        else:
            stream_key = checkpoint_service.make_stream_key(
                stream_type,
                provider_symbol,
            )

        saved_checkpoint = checkpoint_service.get_checkpoint(stream_key)

        resume_date = checkpoint_service.get_resume_date(
            start_date,
            end_date,
            saved_checkpoint,
        )
    else:
        resume_date = start_date

    chunks = (
        list(date_chunks(resume_date, end_date, chunk_days))
        if resume_date <= end_date
        else []
    )

    totals = {
        "candles_received": 0,
        "inserted": 0,
        "updated": 0,
        "skipped": 0,
        "rejected_out_of_session": 0,
        "rejected_invalid": 0,
    }

    actual_timestamps = []
    rejected_invalid_details = []

    # Preserve the normal defaults and all explicitly supplied flags.
    use_muhurat_cont_flag = (
        cont_flag is None
        and stream_type == "future"
        and timeframe == "1m"
    )

    if cont_flag is None:
        cont_flag = "1" if stream_type == "index" else "0"
    elif cont_flag not in {"0", "1"}:
        raise ValueError("cont_flag must be '0' or '1'")

    # Isolate the Muhurat date so cont_flag="1" is never applied to
    # ordinary sessions that happen to share a 30-day API chunk.
    collection_chunks = []

    for chunk_start, chunk_end in chunks:
        if (
            use_muhurat_cont_flag
            and chunk_start <= MUHURAT_SESSION_DATE <= chunk_end
        ):
            if chunk_start < MUHURAT_SESSION_DATE:
                collection_chunks.append(
                    (chunk_start, MUHURAT_SESSION_DATE - timedelta(days=1))
                )

            collection_chunks.append(
                (MUHURAT_SESSION_DATE, MUHURAT_SESSION_DATE)
            )

            if MUHURAT_SESSION_DATE < chunk_end:
                collection_chunks.append(
                    (MUHURAT_SESSION_DATE + timedelta(days=1), chunk_end)
                )
        else:
            collection_chunks.append((chunk_start, chunk_end))

    resolution = fyers_resolution(timeframe)

    if checkpoint_service is not None:
        checkpoint_service.mark_running(stream_key)

    seen_non_empty_chunk = False

    try:
        for chunk_start, chunk_end in collection_chunks:
            chunk_cont_flag = (
                "1"
                if (
                    use_muhurat_cont_flag
                    and chunk_start == MUHURAT_SESSION_DATE
                    and chunk_end == MUHURAT_SESSION_DATE
                )
                else cont_flag
            )
            chunk_totals = {
                "candles_received": 0,
                "inserted": 0,
                "updated": 0,
                "skipped": 0,
            }

            response = client.history(
                symbol=provider_symbol,
                resolution=resolution,
                range_from=chunk_start.isoformat(),
                range_to=chunk_end.isoformat(),
                date_format="1",
                cont_flag=chunk_cont_flag,
            )

            rejected_candles = []
            records = adapt_fyers_candles(
                response,
                provider_symbol=provider_symbol,
                timeframe=resolution,
                skip_invalid_candles=True,
                rejected_candles=rejected_candles,
            )

            totals["rejected_invalid"] += len(rejected_candles)
            rejected_invalid_details.extend(rejected_candles)

            # A chunk with no valid records must not be marked successful.
            if not records:
                if (
                    allow_empty_leading_chunks
                    and not seen_non_empty_chunk
                    and not rejected_candles
                ):
                    continue
                detail = rejected_candles[:5]
                raise RuntimeError(
                    f"No valid candles for {provider_symbol}: "
                    f"{chunk_start} to {chunk_end}. "
                    f"Rejected OHLC candles: {detail}"
                )

            seen_non_empty_chunk = True

            # Reject candles outside the requested calendar-date range.
            for record in records:
                timestamp = record["timestamp"]
                candle_date = timestamp.astimezone(IST).date()

                if not (chunk_start <= candle_date <= chunk_end):
                    raise RuntimeError(
                        f"FYERS returned an out-of-range candle for "
                        f"{provider_symbol}: {timestamp.isoformat()} "
                        f"(requested {chunk_start} to {chunk_end})"
                    )

            totals["candles_received"] += len(records)
            chunk_totals["candles_received"] += len(records)

            valid_records = []

            for record in records:
                timestamp = record["timestamp"]

                if not is_session_candle(
                    timestamp,
                    stream_type,
                    timeframe,
                ):
                    totals["rejected_out_of_session"] += 1
                    continue

                valid_records.append(record)
                actual_timestamps.append(timestamp)

            if not valid_records:
                raise RuntimeError(
                    f"No valid in-session candles for {provider_symbol}: "
                    f"{chunk_start} to {chunk_end}"
                )

            # Validate every returned completed session before any persistence
            # or checkpoint advancement (skipped only when sparse far-month sessions are explicitly allowed).
            if strict_session_coverage:
                accounted_invalid = {
                    datetime.fromisoformat(item["timestamp"])
                    for item in rejected_candles
                }
                if accounted_invalid:
                    validate_completed_session_coverage(
                        [record["timestamp"] for record in valid_records],
                        stream_type,
                        timeframe,
                        now,
                        provider_symbol,
                        accounted_invalid_timestamps=accounted_invalid,
                    )
                else:
                    validate_completed_session_coverage(
                        [record["timestamp"] for record in valid_records],
                        stream_type,
                        timeframe,
                        now,
                        provider_symbol,
                    )

            # Persist complete and provisional candles separately.
            groups = defaultdict(list)

            for record in valid_records:
                complete = candle_is_complete(
                    record["timestamp"],
                    stream_type,
                    now,
                    timeframe,
                )

                groups[complete].append(record)

            for complete, batch in groups.items():

                if timeframe == "1m":
                    result = persist_fn(
                        batch,
                        stream_type=stream_type,
                        provider_symbol=provider_symbol,
                        is_complete=complete,
                        timeframe="1m",
                    )
                else:
                    # Preserve compatibility with existing 5m callers
                    # and persistence test doubles.
                    result = persist_fn(
                        batch,
                        stream_type=stream_type,
                        provider_symbol=provider_symbol,
                        is_complete=complete,
                    )

                totals["inserted"] += result.inserted
                totals["updated"] += result.updated
                totals["skipped"] += result.skipped

                chunk_totals["inserted"] += result.inserted
                chunk_totals["updated"] += result.updated
                chunk_totals["skipped"] += result.skipped

            # Advance checkpoint only after every batch has persisted.
            if checkpoint_service is not None:
                checkpoint_service.mark_chunk_succeeded(
                    stream_key,
                    chunk_start,
                    chunk_end,
                    **chunk_totals,
                )

        if collection_chunks and not seen_non_empty_chunk:
            raise RuntimeError(
                f"No valid candles for {provider_symbol}: "
                f"{resume_date} to {end_date}. "
                "All requested chunks were empty."
            )

        if checkpoint_service is not None:
            checkpoint_service.mark_completed(stream_key)

    except Exception as exc:
        if checkpoint_service is not None:
            try:
                checkpoint_service.mark_failed(stream_key, exc)
            except Exception:
                # Preserve the original collection failure.
                pass

        raise

    actual_timestamps.sort()

    candidate_missing = find_candidate_missing_candles(
        actual_timestamps,
        stream_type,
        timeframe,
    )

    return HistoricalCollectionReport(
        stream_type=stream_type,
        provider_symbol=provider_symbol,
        requested_from=start_date,
        requested_to=end_date,
        chunks_requested=len(chunks),
        candles_received=totals["candles_received"],
        inserted=totals["inserted"],
        updated=totals["updated"],
        skipped=totals["skipped"],
        rejected_out_of_session=totals["rejected_out_of_session"],
        first_candle_at=(
            actual_timestamps[0] if actual_timestamps else None
        ),
        last_candle_at=(
            actual_timestamps[-1] if actual_timestamps else None
        ),
        candidate_missing_count=len(candidate_missing),
        candidate_missing_timestamps=tuple(candidate_missing),
        rejected_invalid_count=totals["rejected_invalid"],
        rejected_invalid_details=tuple(rejected_invalid_details),
    )
