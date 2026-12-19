
"""Durable collection checkpoints in the prediction database."""

from datetime import date, timedelta
from typing import Any

from django.db import transaction
from django.utils import timezone

from prediction_store.models import PredictionCollectionCheckpoint


PREDICTION_DB = "prediction"
DEFAULT_OVERLAP_DAYS = 1


def normalize_timeframe(timeframe: str) -> str:
    """Normalize supported candle timeframes."""
    value = str(timeframe).strip().lower()

    if value in {"1", "1m"}:
        return "1m"

    if value in {"5", "5m"}:
        return "5m"

    raise ValueError("Supported checkpoint timeframes are 1m and 5m")


def make_stream_key(
    stream_type: str,
    provider_symbol: str,
    timeframe: str = "5m",
) -> str:
    """Create a unique checkpoint key for an exact data stream.

    Existing 5-minute checkpoint keys are preserved for compatibility.
    One-minute streams receive independent checkpoint keys.
    """

    stream_type = stream_type.strip().lower()
    provider_symbol = provider_symbol.strip()
    timeframe = normalize_timeframe(timeframe)

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if not provider_symbol:
        raise ValueError("provider_symbol is required")

    if timeframe == "5m":
        stream_key = f"{stream_type}:{provider_symbol}"
    else:
        stream_key = f"{stream_type}:1m:{provider_symbol}"

    if len(stream_key) > 160:
        raise ValueError("Checkpoint stream key exceeds 160 characters")

    return stream_key


def get_checkpoint(stream_key: str):
    """Read one checkpoint from the prediction database."""
    return (
        PredictionCollectionCheckpoint.objects.using(PREDICTION_DB)
        .filter(stream_key=stream_key)
        .first()
    )


def get_resume_date(
    start_date: date,
    end_date: date,
    checkpoint: Any = None,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
) -> date:
    """Return a safe resume date, including reconciliation overlap.

    A date after end_date means the requested range is already covered.
    """

    if end_date < start_date:
        raise ValueError("end_date cannot be earlier than start_date")

    if overlap_days < 0:
        raise ValueError("overlap_days cannot be negative")

    if checkpoint is None:
        return start_date

    metadata = checkpoint.metadata or {}
    last_successful_end = metadata.get("last_successful_chunk_end")

    if not last_successful_end:
        return start_date

    try:
        last_date = date.fromisoformat(last_successful_end)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Checkpoint has an invalid last_successful_chunk_end date"
        ) from exc

    if last_date >= end_date:
        # Recheck the latest overlap on every run, including same-day refreshes.
        return max(start_date, end_date - timedelta(days=overlap_days))

    return max(
        start_date,
        last_date - timedelta(days=overlap_days),
    )


def mark_running(stream_key: str):
    """Create or mark a stream checkpoint as running."""

    manager = PredictionCollectionCheckpoint.objects.using(PREDICTION_DB)

    checkpoint, created = manager.get_or_create(
        stream_key=stream_key,
        defaults={
            "status": "RUNNING",
            "metadata": {},
            "last_error": "",
        },
    )

    if not created:
        checkpoint.status = "RUNNING"
        checkpoint.last_error = ""
        checkpoint.save(
            using=PREDICTION_DB,
            update_fields=["status", "last_error", "updated_at"],
        )

    return checkpoint


def mark_chunk_succeeded(
    stream_key: str,
    chunk_start: date,
    chunk_end: date,
    *,
    candles_received: int,
    inserted: int,
    updated: int,
    skipped: int,
):
    """Record a chunk only after all its candle batches have persisted."""

    if chunk_end < chunk_start:
        raise ValueError("chunk_end cannot be earlier than chunk_start")

    if min(candles_received, inserted, updated, skipped) < 0:
        raise ValueError("Checkpoint counts cannot be negative")

    with transaction.atomic(using=PREDICTION_DB):
        manager = PredictionCollectionCheckpoint.objects.using(PREDICTION_DB)

        checkpoint, _ = manager.get_or_create(
            stream_key=stream_key,
            defaults={
                "status": "RUNNING",
                "metadata": {},
                "last_error": "",
            },
        )

        metadata = dict(checkpoint.metadata or {})
        metadata.update({
            "last_successful_chunk_start": chunk_start.isoformat(),
            "last_successful_chunk_end": chunk_end.isoformat(),
            "last_chunk_candles_received": candles_received,
            "last_chunk_inserted": inserted,
            "last_chunk_updated": updated,
            "last_chunk_skipped": skipped,
        })

        completed_at = timezone.now()

        checkpoint.metadata = metadata
        checkpoint.last_completed_at = completed_at
        checkpoint.last_reconciled_at = completed_at
        checkpoint.status = "RUNNING"
        checkpoint.last_error = ""

        checkpoint.save(
            using=PREDICTION_DB,
            update_fields=[
                "metadata",
                "last_completed_at",
                "last_reconciled_at",
                "status",
                "last_error",
                "updated_at",
            ],
        )

    return checkpoint


def mark_completed(stream_key: str):
    """Mark a stream complete without changing successful chunk dates."""

    manager = PredictionCollectionCheckpoint.objects.using(PREDICTION_DB)
    checkpoint = manager.get(stream_key=stream_key)

    checkpoint.status = "COMPLETED"
    checkpoint.last_error = ""

    checkpoint.save(
        using=PREDICTION_DB,
        update_fields=["status", "last_error", "updated_at"],
    )

    return checkpoint


def mark_failed(stream_key: str, error: Exception):
    """Record failure while preserving the last successful chunk."""

    manager = PredictionCollectionCheckpoint.objects.using(PREDICTION_DB)

    checkpoint, _ = manager.get_or_create(
        stream_key=stream_key,
        defaults={
            "status": "FAILED",
            "metadata": {},
            "last_error": "",
        },
    )

    checkpoint.status = "FAILED"
    checkpoint.last_error = str(error)[:4000]

    checkpoint.save(
        using=PREDICTION_DB,
        update_fields=["status", "last_error", "updated_at"],
    )

    return checkpoint
