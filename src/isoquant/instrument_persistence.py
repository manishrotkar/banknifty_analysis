"""Safe persistence for validated instrument metadata."""

from dataclasses import dataclass
from typing import Any, Mapping

from .instrument_ingestion import validate_instrument_records


@dataclass(frozen=True)
class InstrumentPersistenceResult:
    inserted: int
    updated: int
    skipped: int


def _has_value(value: Any) -> bool:
    """Return whether a value is present and non-empty."""
    return value is not None and value != ""


def _build_updates(existing: Any, incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Build conservative updates without erasing known metadata."""
    existing_verified = bool(existing.metadata_verified)
    incoming_verified = incoming["metadata_verified"]
    updates: dict[str, Any] = {}

    fields = (
        "symbol",
        "instrument_type",
        "underlying_symbol",
        "expiry_date",
        "strike_price",
        "option_type",
        "lot_size",
        "strike_step",
        "is_active",
    )

    # Unverified data must not change a verified instrument.
    if existing_verified and not incoming_verified:
        return updates

    for field in fields:
        new_value = incoming.get(field)
        old_value = getattr(existing, field)

        # Preserve existing values when incoming data is missing.
        if not _has_value(new_value):
            continue

        if new_value != old_value:
            updates[field] = new_value

    if incoming_verified and not existing_verified:
        updates["metadata_verified"] = True

    if incoming_verified and _has_value(incoming.get("metadata_source")):
        updates["metadata_source"] = incoming["metadata_source"]

    return updates


def persist_instrument_records(records):
    """Validate a batch and persist it atomically.

    Django must be initialized before this function is called.
    """
    from django.db import transaction
    from django.utils import timezone
    from chain.models import MarketInstrument

    normalized = validate_instrument_records(list(records))
    inserted = 0
    updated = 0
    skipped = 0

    with transaction.atomic():
        for item in normalized:
            key = {
                "provider": item["provider"],
                "exchange": item["exchange"],
                "provider_symbol": item["provider_symbol"],
            }
            existing = MarketInstrument.objects.filter(**key).first()

            if existing is None:
                values = dict(item)
                values["underlying_symbol"] = values["underlying_symbol"] or ""
                values["option_type"] = values["option_type"] or ""
                values["metadata_source"] = values["metadata_source"] or ""
                if values["metadata_verified"]:
                    values["metadata_updated_at"] = timezone.now()
                MarketInstrument.objects.create(**values)
                inserted += 1
                continue

            changes = _build_updates(existing, item)
            if changes:
                if item["metadata_verified"] and changes.get("metadata_verified"):
                    changes["metadata_updated_at"] = timezone.now()
                for field, value in changes.items():
                    setattr(existing, field, value)
                existing.save(update_fields=list(changes) + ["updated_at"])
                updated += 1
            else:
                skipped += 1

    return InstrumentPersistenceResult(
        inserted=inserted,
        updated=updated,
        skipped=skipped,
    )
