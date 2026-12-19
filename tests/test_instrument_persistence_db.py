import os
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "isoquant_django.settings")

import django
django.setup()

from src.isoquant.instrument_persistence import persist_instrument_records


def _record():
    return {
        "provider": "FYERS",
        "exchange": "NSE",
        "symbol": "BANKNIFTY",
        "provider_symbol": "NSE:NIFTYBANK-INDEX",
        "instrument_type": "INDEX",
    }


def test_persistence_inserts_new_instrument():
    manager = MagicMock()
    manager.filter.return_value.first.return_value = None

    with (
        patch("django.db.transaction.atomic", return_value=nullcontext()),
        patch("chain.models.MarketInstrument") as model,
    ):
        model.objects = manager
        result = persist_instrument_records([_record()])

    assert result.inserted == 1
    assert result.updated == 0
    assert result.skipped == 0
    model.objects.create.assert_called_once()


def test_persistence_skips_unchanged_existing_instrument():
    existing = MagicMock()
    existing.metadata_verified = True
    existing.symbol = "BANKNIFTY"
    existing.instrument_type = "INDEX"
    existing.underlying_symbol = ""
    existing.expiry_date = None
    existing.strike_price = None
    existing.option_type = ""
    existing.lot_size = None
    existing.strike_step = None
    existing.is_active = True
    existing.metadata_source = ""

    manager = MagicMock()
    manager.filter.return_value.first.return_value = existing

    with (
        patch("django.db.transaction.atomic", return_value=nullcontext()),
        patch("chain.models.MarketInstrument") as model,
    ):
        model.objects = manager
        result = persist_instrument_records([_record()])

    assert result.inserted == 0
    assert result.updated == 0
    assert result.skipped == 1
    existing.save.assert_not_called()


def test_invalid_batch_fails_before_database_access():
    manager = MagicMock()

    with (
        patch("django.db.transaction.atomic", return_value=nullcontext()),
        patch("chain.models.MarketInstrument") as model,
    ):
        model.objects = manager
        bad = _record()
        bad["lot_size"] = 0

        try:
            persist_instrument_records([bad])
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid batch should be rejected")

        manager.filter.assert_not_called()
        model.objects.create.assert_not_called()
