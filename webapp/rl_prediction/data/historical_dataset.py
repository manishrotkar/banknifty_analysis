"""Read-only historical datasets for RL training.

Each yielded dataset belongs to exactly one symbol, futures contract
and timeframe. Source prediction database records are never modified.
"""

from collections import deque
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from prediction_store.models import (
    PredictionAggregateCandle,
    PredictionFutureContract,
)

from .futures_repository import SUPPORTED_SYMBOLS


PREDICTION_DB = "prediction"
SUPPORTED_TIMEFRAMES = ("5m", "15m", "1h", "1d")
MIN_CANDLES = 30
BATCH_SIZE = 2000


@dataclass
class HistoricalDataset:
    symbol: str
    contract_id: int
    contract_symbol: str
    provider_symbol: str
    expiry_date: str
    timeframe: str
    timestamps: list
    candles: np.ndarray

    @property
    def sample_count(self):
        return len(self.candles)



def _build_index_feature_map(index_rows):
    """Build causal BANKNIFTY index features keyed by candle timestamp.

    Each feature uses only the current and earlier completed index candles.
    Volume ratio uses the preceding 20 available volume observations.
    """
    features = {}
    previous_close = None
    previous_volumes = deque(maxlen=20)

    for timestamp, open_price, high, low, close, volume in index_rows:
        o = float(open_price)
        h = float(high)
        l = float(low)
        c = float(close)

        if not np.isfinite([o, h, l, c]).all():
            raise ValueError(
                f"Non-finite BANKNIFTY index OHLC: {timestamp}"
            )

        if o <= 0 or c <= 0 or h < l or h < max(o, c) or l > min(o, c):
            raise ValueError(
                f"Invalid BANKNIFTY index OHLC: {timestamp}"
            )

        if volume is None:
            volume_available = 0.0
            volume_ratio = 0.0
        else:
            current_volume = float(volume)

            if not np.isfinite(current_volume) or current_volume < 0:
                raise ValueError(
                    f"Invalid BANKNIFTY index volume: {timestamp}"
                )

            volume_available = 1.0

            if previous_volumes:
                baseline = sum(previous_volumes) / len(previous_volumes)
                volume_ratio = (
                    current_volume / baseline if baseline > 0 else 0.0
                )
            else:
                volume_ratio = 0.0

            previous_volumes.append(current_volume)

        index_return = (
            (c / previous_close - 1.0) * 100.0
            if previous_close is not None
            else 0.0
        )
        index_range = (
            (h - l) / previous_close * 100.0
            if previous_close is not None
            else 0.0
        )
        index_body = (c - o) / o * 100.0

        feature_row = [
            index_return,
            index_range,
            index_body,
            volume_ratio,
            1.0,
            volume_available,
        ]

        if not np.isfinite(feature_row).all():
            raise ValueError(
                f"Non-finite BANKNIFTY index features: {timestamp}"
            )

        features[timestamp] = feature_row
        previous_close = c

    return features


def iter_historical_datasets(
    symbols=None,
    timeframes=SUPPORTED_TIMEFRAMES,
    min_candles=MIN_CANDLES,
) -> Iterator[HistoricalDataset]:
    """Yield chronological, contract-isolated datasets.

    Candle columns:
        0-6: futures OHLCV, open interest and OI availability
        7: index return percentage
        8: index range percentage
        9: index body percentage
        10: index volume ratio (preceding 20 available observations)
        11: index_available
        12: index_volume_available
    """
    selected_symbols = (
        tuple(symbol.upper().strip() for symbol in symbols)
        if symbols is not None
        else SUPPORTED_SYMBOLS
    )
    selected_timeframes = tuple(timeframes)

    unknown_symbols = set(selected_symbols) - set(SUPPORTED_SYMBOLS)
    if unknown_symbols:
        raise ValueError(
            f"Unsupported symbols: {sorted(unknown_symbols)}"
        )

    invalid_timeframes = (
        set(selected_timeframes) - set(SUPPORTED_TIMEFRAMES)
    )
    if invalid_timeframes:
        raise ValueError(
            f"Unsupported timeframes: {sorted(invalid_timeframes)}"
        )

    if min_candles < 3:
        raise ValueError("min_candles must be at least 3.")

    # Load completed BANKNIFTY index candles chronologically.
    # The feature builder uses only current and earlier observations.
    index_features_by_timeframe = {}

    for timeframe in selected_timeframes:
        index_rows = (
            PredictionAggregateCandle.objects.using(PREDICTION_DB)
            .filter(
                instrument__symbol="BANKNIFTY",
                timeframe=timeframe,
                is_complete=True,
            )
            .order_by("timestamp")
            .values_list(
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
            )
        )

        index_features_by_timeframe[timeframe] = (
            _build_index_feature_map(
                index_rows.iterator(chunk_size=BATCH_SIZE)
            )
        )

    contracts = (
        PredictionFutureContract.objects.using(PREDICTION_DB)
        .filter(underlying__symbol__in=selected_symbols)
        .select_related("underlying")
        .order_by("underlying__symbol", "expiry_date")
    )

    for contract in contracts.iterator(chunk_size=100):
        for timeframe in selected_timeframes:
            rows = (
                PredictionAggregateCandle.objects.using(PREDICTION_DB)
                .filter(
                    future_contract_id=contract.pk,
                    timeframe=timeframe,
                    is_complete=True,
                )
                .order_by("timestamp")
                .values_list(
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "open_interest",
                )
            )

            timestamps = []
            values = []
            last_oi = None

            for (
                timestamp,
                open_price,
                high,
                low,
                close,
                volume,
                open_interest,
            ) in rows.iterator(chunk_size=BATCH_SIZE):

                o = float(open_price)
                h = float(high)
                l = float(low)
                c = float(close)

                if volume is None:
                    raise ValueError(
                        f"Missing volume: {contract.provider_symbol} "
                        f"{timeframe} {timestamp}"
                    )

                v = float(volume)
                oi_available = 1.0 if open_interest is not None else 0.0

                if open_interest is not None:
                    last_oi = float(open_interest)

                # Leading missing OI: zero plus an explicit missing flag.
                oi_value = last_oi if last_oi is not None else 0.0

                # Exact timestamp match: never forward-fill index features.
                index_fields = index_features_by_timeframe[timeframe].get(
                    timestamp,
                    [0.0] * 6,
                )

                candle = [
                    o, h, l, c, v, oi_value, oi_available,
                    *index_fields,
                ]

                if not np.isfinite(candle).all():
                    raise ValueError(
                        f"Non-finite candle: {contract.provider_symbol} "
                        f"{timeframe} {timestamp}"
                    )

                if c <= 0 or h < l or h < max(o, c) or l > min(o, c):
                    raise ValueError(
                        f"Invalid OHLC candle: {contract.provider_symbol} "
                        f"{timeframe} {timestamp}"
                    )

                if v < 0 or oi_value < 0:
                    raise ValueError(
                        f"Negative volume/OI: {contract.provider_symbol} "
                        f"{timeframe} {timestamp}"
                    )

                timestamps.append(timestamp)
                values.append(candle)

            if len(values) < min_candles:
                continue

            yield HistoricalDataset(
                symbol=contract.underlying.symbol,
                contract_id=contract.pk,
                contract_symbol=contract.symbol,
                provider_symbol=contract.provider_symbol,
                expiry_date=str(contract.expiry_date),
                timeframe=timeframe,
                timestamps=timestamps,
                candles=np.asarray(values, dtype=np.float64),
            )
