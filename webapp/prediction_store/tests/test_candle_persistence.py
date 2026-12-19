from datetime import datetime, timezone as dt_timezone
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from django.db import IntegrityError

from prediction_store.models import (
    PredictionFutureCandle,
    PredictionFutureContract,
    PredictionIndexCandle,
    PredictionInstrument,
)
from prediction_store.services.candle_persistence import (
    persist_prediction_candles,
)


def candle_record(
    provider_symbol="NSE:BANKNIFTY26NOVFUT",
    timestamp=None,
    open_interest=125000,
    timeframe="5",
):
    return {
        "provider_symbol": provider_symbol,
        "timeframe": timeframe,
        "timestamp": timestamp or datetime(
            2026, 10, 29, 3, 45, tzinfo=dt_timezone.utc
        ),
        "open_price": 55000,
        "high_price": 55100,
        "low_price": 54900,
        "close_price": 55050,
        "volume": 1000,
        "open_interest": open_interest,
        "source": "FYERS",
    }


class PredictionCandlePersistenceTests(TestCase):

    def test_empty_batch_does_not_access_database(self):
        result = persist_prediction_candles(
            [],
            stream_type="future",
            provider_symbol="NSE:BANKNIFTY26NOVFUT",
        )
        self.assertEqual(result.inserted, 0)
        self.assertEqual(result.updated, 0)
        self.assertEqual(result.skipped, 0)

    def test_rejects_unknown_stream_type(self):
        with self.assertRaises(ValueError):
            persist_prediction_candles(
                [candle_record()],
                stream_type="option",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

    def test_rejects_mismatched_provider_symbol(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            persist_prediction_candles(
                [candle_record(provider_symbol="NSE:SBIN26NOVFUT")],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

    def test_rejects_non_five_minute_record(self):
        with self.assertRaisesRegex(ValueError, "5-minute"):
            persist_prediction_candles(
                [candle_record(timeframe="1")],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

    def test_rejects_duplicate_timestamps_in_batch(self):
        record = candle_record()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            persist_prediction_candles(
                [record, record.copy()],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_inserts_new_future_candle(self, atomic):
        contract = object()
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = contract
        contract_manager.filter.return_value = contract_query

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = None
        candle_manager.filter.return_value = candle_query

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record()],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

        self.assertEqual(result.inserted, 1)
        self.assertEqual(result.updated, 0)
        self.assertEqual(result.skipped, 0)
        candle_manager.create.assert_called_once()
        create_kwargs = candle_manager.create.call_args.kwargs

        # PredictionFutureCandle uses the model field named "contract".
        self.assertIs(create_kwargs["contract"], contract)
        self.assertNotIn("future_contract", create_kwargs)

        self.assertEqual(create_kwargs["open_interest"], 125000)
        self.assertEqual(atomic.call_count, 2)
        self.assertEqual(
            [call.kwargs for call in atomic.call_args_list],
            [{"using": "prediction"}, {"using": "prediction"}],
        )

    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_preserves_existing_oi_when_incoming_oi_is_none(self, atomic):
        contract = object()
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = contract
        contract_manager.filter.return_value = contract_query

        existing = SimpleNamespace(
            open=55000,
            high=55100,
            low=54900,
            close=55000,
            volume=1000,
            source="FYERS",
            is_complete=False,
            open_interest=125000,
            save=MagicMock(),
        )

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = existing
        candle_manager.filter.return_value = candle_query

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record(open_interest=None)],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

        self.assertEqual(result.updated, 1)
        self.assertEqual(existing.open_interest, 125000)
        self.assertNotIn("open_interest", existing.save.call_args.kwargs["update_fields"])

    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_inserts_candle_for_inactive_registered_future_contract(self, atomic):
        contract = SimpleNamespace(is_active=False)

        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = contract
        contract_manager.filter.return_value = contract_query

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = None
        candle_manager.filter.return_value = candle_query

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record(provider_symbol="NSE:BANKNIFTY26OCTFUT")],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26OCTFUT",
            )

        self.assertEqual(result.inserted, 1)
        contract_manager.filter.assert_called_once_with(
            provider_symbol="NSE:BANKNIFTY26OCTFUT"
        )
        candle_manager.create.assert_called_once()

    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_rejects_unknown_future_contract(self, atomic):
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = None
        contract_manager.filter.return_value = contract_query

        with patch.object(
            PredictionFutureContract.objects,
            "using",
            return_value=contract_manager,
        ):
            with self.assertRaisesRegex(
                ValueError, "Registered prediction futures contract not found"
            ):
                persist_prediction_candles(
                    [candle_record()],
                    stream_type="future",
                    provider_symbol="NSE:BANKNIFTY26NOVFUT",
                )


    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_inserts_new_index_candle_without_oi(self, atomic):
        symbol = "NSE:NIFTYBANK-INDEX"
        instrument_manager = MagicMock()
        instrument_query = MagicMock()
        instrument_query.first.return_value = object()
        instrument_manager.filter.return_value = instrument_query

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = None
        candle_manager.filter.return_value = candle_query

        record = candle_record(
            provider_symbol=symbol,
            open_interest=None,
        )

        with (
            patch.object(
                PredictionInstrument.objects,
                "using",
                return_value=instrument_manager,
            ),
            patch.object(
                PredictionIndexCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [record],
                stream_type="index",
                provider_symbol=symbol,
            )

        self.assertEqual(result.inserted, 1)
        candle_manager.create.assert_called_once()
        self.assertNotIn(
            "open_interest",
            candle_manager.create.call_args.kwargs,
        )
        self.assertEqual(atomic.call_count, 2)
        self.assertEqual(
            [call.kwargs for call in atomic.call_args_list],
            [{"using": "prediction"}, {"using": "prediction"}],
        )




    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_completed_historical_future_candle_is_immutable(self, atomic):
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = object()
        contract_manager.filter.return_value = contract_query

        existing = SimpleNamespace(
            open=55000,
            high=55100,
            low=54900,
            close=55000,
            volume=1000,
            source="FYERS",
            is_complete=True,
            open_interest=125000,
            save=MagicMock(),
        )

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = existing
        candle_manager.filter.return_value = candle_query

        corrected = candle_record(open_interest=130000)
        corrected["close_price"] = 55075
        corrected["volume"] = 1200
        corrected["source"] = "OTHER"

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [corrected],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

        self.assertEqual(result.inserted, 0)
        self.assertEqual(result.updated, 0)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(existing.open, 55000)
        self.assertEqual(existing.high, 55100)
        self.assertEqual(existing.low, 54900)
        self.assertEqual(existing.close, 55000)
        self.assertEqual(existing.volume, 1000)
        self.assertEqual(existing.open_interest, 125000)
        self.assertEqual(existing.source, "FYERS")
        self.assertTrue(existing.is_complete)
        existing.save.assert_not_called()
        atomic.assert_called_once_with(using="prediction")


    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_completed_candle_cannot_be_downgraded(self, atomic):
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = object()
        contract_manager.filter.return_value = contract_query

        existing = SimpleNamespace(
            open=55000,
            high=55100,
            low=54900,
            close=55050,
            volume=1000,
            source="FYERS",
            is_complete=True,
            open_interest=125000,
            save=MagicMock(),
        )

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = existing
        candle_manager.filter.return_value = candle_query

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record()],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                is_complete=False,
            )

        self.assertTrue(existing.is_complete)
        self.assertEqual(result.updated, 0)
        self.assertEqual(result.skipped, 1)
        existing.save.assert_not_called()

    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_incomplete_candle_can_be_promoted_to_complete(self, atomic):
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = object()
        contract_manager.filter.return_value = contract_query

        existing = SimpleNamespace(
            open=55000,
            high=55100,
            low=54900,
            close=55050,
            volume=1000,
            source="FYERS",
            is_complete=False,
            open_interest=125000,
            save=MagicMock(),
        )

        candle_manager = MagicMock()
        candle_query = MagicMock()
        candle_query.first.return_value = existing
        candle_manager.filter.return_value = candle_query

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record()],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                is_complete=True,
            )

        self.assertTrue(existing.is_complete)
        self.assertEqual(result.updated, 1)
        self.assertIn(
            "is_complete",
            existing.save.call_args.kwargs["update_fields"],
        )


    @patch("prediction_store.services.candle_persistence.transaction.atomic")
    def test_concurrent_insert_of_completed_candle_is_skipped(self, atomic):
        contract_manager = MagicMock()
        contract_query = MagicMock()
        contract_query.first.return_value = object()
        contract_manager.filter.return_value = contract_query

        existing = SimpleNamespace(
            open=55000,
            high=55100,
            low=54900,
            close=55000,
            volume=1000,
            source="FYERS",
            is_complete=True,
            open_interest=125000,
            save=MagicMock(),
        )

        candle_manager = MagicMock()
        initial_query = MagicMock()
        initial_query.first.return_value = None
        race_query = MagicMock()
        race_query.first.return_value = existing
        candle_manager.filter.side_effect = [initial_query, race_query]
        candle_manager.create.side_effect = IntegrityError("duplicate key")

        with (
            patch.object(
                PredictionFutureContract.objects,
                "using",
                return_value=contract_manager,
            ),
            patch.object(
                PredictionFutureCandle.objects,
                "using",
                return_value=candle_manager,
            ),
        ):
            result = persist_prediction_candles(
                [candle_record()],
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
            )

        self.assertEqual(result.inserted, 0)
        self.assertEqual(result.updated, 0)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(candle_manager.filter.call_count, 2)
        candle_manager.create.assert_called_once()
        existing.save.assert_not_called()
        self.assertTrue(existing.is_complete)
        self.assertEqual(existing.close, 55000)
        self.assertEqual(existing.volume, 1000)
        self.assertEqual(existing.open_interest, 125000)


if __name__ == "__main__":
    import unittest
    unittest.main()
