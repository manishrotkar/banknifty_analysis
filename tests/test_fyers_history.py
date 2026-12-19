
from unittest.mock import MagicMock, patch

from webapp.chain.fyers_client import FyersReadOnlyClient, DataSourceError


def test_history_passes_request_to_fyers_sdk():
    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.return_value = {
        "s": "ok",
        "candles": [[1792401300, 55000, 55100, 54900, 55050, 1000]],
    }

    with patch.object(client, "_client", return_value=sdk):
        result = client.history(
            symbol="NSE:NIFTYBANK-INDEX",
            resolution="1",
            range_from="2026-10-19",
            range_to="2026-10-20",
        )

    assert result["s"] == "ok"
    assert len(result["candles"]) == 1
    sdk.history.assert_called_once_with({
        "symbol": "NSE:NIFTYBANK-INDEX",
        "resolution": "1",
        "date_format": "1",
        "range_from": "2026-10-19",
        "range_to": "2026-10-20",
        "cont_flag": "1",
        "oi_flag": "1",
    })


def test_history_rejects_provider_error():
    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.return_value = {"s": "error", "message": "rejected"}

    with patch.object(client, "_client", return_value=sdk):
        try:
            client.history(
                symbol="NSE:NIFTYBANK-INDEX",
                resolution="1",
                range_from="2026-10-19",
                range_to="2026-10-20",
            )
        except DataSourceError:
            return

    raise AssertionError("Expected Fyers history error")


def _reset_history_request_state():
    from webapp.chain import fyers_client

    fyers_client._LAST_HISTORY_REQUEST = 0.0


def test_history_retries_429_dictionary_then_succeeds():
    from webapp.chain import fyers_client

    _reset_history_request_state()

    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.side_effect = [
        {"code": 429, "message": "Too Many Requests"},
        {"s": "ok", "candles": []},
    ]

    with (
        patch.object(client, "_client", return_value=sdk),
        patch.object(fyers_client.time, "sleep") as mocked_sleep,
        patch.object(fyers_client.time, "monotonic", return_value=100.0),
    ):
        result = client.history(
            symbol="NSE:NIFTYBANK-INDEX",
            resolution="1",
            range_from="2026-10-19",
            range_to="2026-10-20",
        )

    assert result["s"] == "ok"
    assert sdk.history.call_count == 2
    assert 2 in [call.args[0] for call in mocked_sleep.call_args_list]


def test_history_429_retry_exhaustion():
    from webapp.chain import fyers_client

    _reset_history_request_state()

    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.return_value = {
        "code": 429,
        "message": "Too Many Requests",
    }

    with (
        patch.object(client, "_client", return_value=sdk),
        patch.object(fyers_client.time, "sleep"),
        patch.object(fyers_client.time, "monotonic", return_value=100.0),
    ):
        try:
            client.history(
                symbol="NSE:NIFTYBANK-INDEX",
                resolution="1",
                range_from="2026-10-19",
                range_to="2026-10-20",
            )
        except DataSourceError as exc:
            assert "maximum retries" in str(exc)
        else:
            raise AssertionError("Expected retry exhaustion error")

    assert sdk.history.call_count == 5


def test_history_does_not_retry_ordinary_provider_error():
    from webapp.chain import fyers_client

    _reset_history_request_state()

    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.return_value = {
        "s": "error",
        "code": -50,
        "message": "Invalid request",
    }

    with (
        patch.object(client, "_client", return_value=sdk),
        patch.object(fyers_client.time, "sleep") as mocked_sleep,
        patch.object(fyers_client.time, "monotonic", return_value=100.0),
    ):
        try:
            client.history(
                symbol="NSE:NIFTYBANK-INDEX",
                resolution="1",
                range_from="2026-10-19",
                range_to="2026-10-20",
            )
        except DataSourceError:
            pass
        else:
            raise AssertionError("Expected provider error")

    assert sdk.history.call_count == 1
    mocked_sleep.assert_not_called()


def test_history_retries_429_exception_then_succeeds():
    from webapp.chain import fyers_client

    _reset_history_request_state()

    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()

    rate_error = Exception("Too Many Requests")
    rate_error.response = MagicMock(status_code=429)

    sdk.history.side_effect = [
        rate_error,
        {"s": "ok", "candles": []},
    ]

    with (
        patch.object(client, "_client", return_value=sdk),
        patch.object(fyers_client.time, "sleep"),
        patch.object(fyers_client.time, "monotonic", return_value=100.0),
    ):
        result = client.history(
            symbol="NSE:NIFTYBANK-INDEX",
            resolution="1",
            range_from="2026-10-19",
            range_to="2026-10-20",
        )

    assert result["s"] == "ok"
    assert sdk.history.call_count == 2

def test_history_enforces_minimum_request_spacing():
    from webapp.chain import fyers_client

    _reset_history_request_state()

    client = FyersReadOnlyClient(token="test-token", client_id="test-app")
    sdk = MagicMock()
    sdk.history.return_value = {"s": "ok", "candles": []}

    clock = [100.0]

    def fake_monotonic():
        return clock[0]

    def fake_sleep(seconds):
        clock[0] += seconds

    with (
        patch.object(client, "_client", return_value=sdk),
        patch.object(fyers_client.time, "sleep", side_effect=fake_sleep) as mocked_sleep,
        patch.object(fyers_client.time, "monotonic", side_effect=fake_monotonic),
    ):
        for _ in range(2):
            client.history(
                symbol="NSE:NIFTYBANK-INDEX",
                resolution="1",
                range_from="2026-10-19",
                range_to="2026-10-20",
            )

    assert sdk.history.call_count == 2
    assert any(
        abs(call.args[0] - 1.0) < 0.001
        for call in mocked_sleep.call_args_list
    )