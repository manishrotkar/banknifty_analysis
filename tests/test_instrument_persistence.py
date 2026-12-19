from types import SimpleNamespace

from src.isoquant.instrument_persistence import _build_updates


def _existing(**overrides):
    values = {
        "metadata_verified": True,
        "symbol": "BANKNIFTY",
        "instrument_type": "INDEX",
        "underlying_symbol": "",
        "expiry_date": None,
        "strike_price": None,
        "option_type": "",
        "lot_size": None,
        "strike_step": None,
        "is_active": True,
        "metadata_source": "official_master",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _incoming(**overrides):
    values = {
        "metadata_verified": False,
        "symbol": "BANKNIFTY",
        "instrument_type": "INDEX",
        "underlying_symbol": None,
        "expiry_date": None,
        "strike_price": None,
        "option_type": None,
        "lot_size": None,
        "strike_step": None,
        "is_active": False,
        "metadata_source": None,
    }
    values.update(overrides)
    return values


def test_unverified_record_cannot_change_verified_instrument():
    result = _build_updates(_existing(), _incoming(symbol="WRONG"))
    assert result == {}


def test_missing_values_do_not_erase_existing_metadata():
    result = _build_updates(_existing(), _incoming())
    assert result == {}


def test_verified_metadata_upgrades_unverified_record():
    existing = _existing(metadata_verified=False, metadata_source="")
    incoming = _incoming(
        metadata_verified=True,
        metadata_source="official_master",
        lot_size=30,
    )
    result = _build_updates(existing, incoming)
    assert result["metadata_verified"] is True
    assert result["metadata_source"] == "official_master"
    assert result["lot_size"] == 30


def test_verified_record_accepts_verified_metadata_updates():
    result = _build_updates(
        _existing(),
        _incoming(metadata_verified=True, metadata_source="new_master"),
    )
    assert result["metadata_source"] == "new_master"
