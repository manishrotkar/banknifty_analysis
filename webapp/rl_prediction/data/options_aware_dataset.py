"""Read-only, options-aware historical dataset builder for PPO.

The existing futures-only dataset loader and baseline PPO pipeline remain
unchanged. Historical option data is read from its dedicated database.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np
from django.db.models import Count, Q

from historical_options_store.models import (
    HistoricalOptionCandle,
    HistoricalOptionContract,
)

from rl_prediction.data.historical_dataset import (
    iter_historical_datasets,
)
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS


OPTIONS_DB = "historical_options"
SUPPORTED_TIMEFRAMES = ("5m",)

ATM_MONEYNESS_BAND = 0.05
OPTIONS_RESOLUTION = "5"
PCR_RELIABILITY_MIN_COVERAGE = 0.50


class OptionsAwareDatasetError(Exception):
    """Base exception for options-aware dataset construction."""


class OptionsDataUnavailableError(OptionsAwareDatasetError):
    """No usable historical options data was found."""


@dataclass
class OptionsAwareDataset:
    symbol: str
    timeframe: str
    contract_id: int
    contract_symbol: str
    expiry_date: date
    timestamps: list
    futures_candles: np.ndarray
    option_features: np.ndarray
    feature_names: tuple
    metadata: dict

    @property
    def observations(self):
        """Return futures and options features as one numeric matrix."""
        return np.concatenate(
            [self.futures_candles, self.option_features],
            axis=1,
        )


OPTION_FEATURE_NAMES = (
    "ce_oi",
    "pe_oi",
    "pcr_oi",
    "ce_volume",
    "pe_volume",
    "pcr_volume",
    "ce_premium_change_pct",
    "pe_premium_change_pct",
    "ce_oi_change_pct",
    "pe_oi_change_pct",
    "ce_iv",
    "pe_iv",
    "ce_delta",
    "pe_delta",
    "ce_gamma",
    "pe_gamma",
    "ce_theta",
    "pe_theta",
    "ce_vega",
    "pe_vega",
    "ce_long_buildup_proxy",
    "ce_short_buildup_proxy",
    "ce_short_covering_proxy",
    "ce_long_unwinding_proxy",
    "pe_long_buildup_proxy",
    "pe_short_buildup_proxy",
    "pe_short_covering_proxy",
    "pe_long_unwinding_proxy",
    "option_contract_count",
    "ce_contract_count",
    "pe_contract_count",
    "option_coverage_ratio",
    "option_data_available",
    "ce_greek_coverage",
    "pe_greek_coverage",
    "pcr_oi_reliable",
    "pcr_volume_reliable",
    "ce_oi_available",
    "pe_oi_available",
)


def _as_float(value):
    if value is None:
        return np.nan
    return float(value)


def _safe_pct_change(current, previous):
    if current is None or previous is None:
        return np.nan
    previous = float(previous)
    if previous == 0:
        return np.nan
    return (float(current) / previous - 1.0) * 100.0


def _mean(values):
    valid = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return float(np.mean(valid)) if valid else np.nan


def _weighted_mean(values, weights):
    pairs = [
        (float(value), float(weight))
        for value, weight in zip(values, weights)
        if (
            value is not None
            and weight is not None
            and np.isfinite(float(value))
            and np.isfinite(float(weight))
            and float(weight) > 0
        )
    ]
    if not pairs:
        return _mean(values)
    total_weight = sum(weight for _, weight in pairs)
    return sum(value * weight for value, weight in pairs) / total_weight


def _greek_coverage(rows):
    """Fraction of selected contracts with all five IV/Greek values."""
    fields = ("iv", "delta", "gamma", "theta", "vega")
    if not rows:
        return 0.0

    complete = sum(
        all(
            row[field] is not None and np.isfinite(row[field])
            for field in fields
        )
        for row in rows
    )
    return complete / len(rows)


def _classify_buildup(price_change, oi_change):
    """Return price/OI-derived proxies, not actual participant attribution."""
    if not np.isfinite(price_change) or not np.isfinite(oi_change):
        return (0.0, 0.0, 0.0, 0.0)

    return (
        float(price_change > 0 and oi_change > 0),
        float(price_change < 0 and oi_change > 0),
        float(price_change > 0 and oi_change < 0),
        float(price_change < 0 and oi_change < 0),
    )


def _select_option_expiry(symbol, preferred_expiry=None):
    contracts = (
        HistoricalOptionContract.objects.using(OPTIONS_DB)
        .filter(
            underlying_symbol=symbol,
            status=HistoricalOptionContract.Status.DOWNLOADED,
            resolution=OPTIONS_RESOLUTION,
        )
        .annotate(
            usable_candles=Count(
                "candles",
                filter=Q(
                    candles__resolution=OPTIONS_RESOLUTION,
                    candles__close__isnull=False,
                ),
            )
        )
        .filter(usable_candles__gt=0)
    )

    if preferred_expiry is not None:
        matching = contracts.filter(expiry_date=preferred_expiry)
        if matching.exists():
            return preferred_expiry

    best = (
        contracts.values("expiry_date")
        .annotate(total_candles=Count("candles"))
        .order_by("-total_candles", "expiry_date")
        .first()
    )

    if best is None:
        raise OptionsDataUnavailableError(
            f"No downloaded historical options found for {symbol}."
        )

    return best["expiry_date"]


def _load_option_rows(symbol, expiry_date, start, end):
    contracts = list(
        HistoricalOptionContract.objects.using(OPTIONS_DB)
        .filter(
            underlying_symbol=symbol,
            expiry_date=expiry_date,
            status=HistoricalOptionContract.Status.DOWNLOADED,
            resolution=OPTIONS_RESOLUTION,
        )
        .values(
            "id",
            "strike_price",
            "option_type",
        )
    )

    if not contracts:
        raise OptionsDataUnavailableError(
            f"No option contracts found for {symbol} expiry {expiry_date}."
        )

    contract_map = {
        item["id"]: {
            "strike": float(item["strike_price"]),
            "type": item["option_type"],
        }
        for item in contracts
    }

    rows = (
        HistoricalOptionCandle.objects.using(OPTIONS_DB)
        .filter(
            contract_id__in=contract_map,
            resolution=OPTIONS_RESOLUTION,
            timestamp__gte=start,
            timestamp__lte=end,
            close__isnull=False,
        )
        .order_by("contract_id", "timestamp_epoch")
        .values_list(
            "contract_id",
            "timestamp",
            "close",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "theta",
            "vega",
        )
        .iterator(chunk_size=10000)
    )

    by_timestamp = defaultdict(list)
    previous_by_contract = {}

    for row in rows:
        (
            contract_id,
            timestamp,
            close,
            volume,
            open_interest,
            iv,
            delta,
            gamma,
            theta,
            vega,
        ) = row

        close_value = _as_float(close)
        oi_value = _as_float(open_interest)
        previous = previous_by_contract.get(contract_id)

        premium_change = (
            _safe_pct_change(close_value, previous["close"])
            if previous else np.nan
        )
        oi_change = (
            _safe_pct_change(oi_value, previous["oi"])
            if previous and oi_value is not None
            else np.nan
        )

        previous_by_contract[contract_id] = {
            "close": close_value,
            "oi": oi_value,
        }

        contract = contract_map[contract_id]
        buildup = _classify_buildup(premium_change, oi_change)

        by_timestamp[timestamp].append({
            "contract_id": contract_id,
            "strike": contract["strike"],
            "type": contract["type"],
            "close": close_value,
            "volume": _as_float(volume),
            "oi": oi_value,
            "premium_change": premium_change,
            "oi_change": oi_change,
            "iv": _as_float(iv),
            "delta": _as_float(delta),
            "gamma": _as_float(gamma),
            "theta": _as_float(theta),
            "vega": _as_float(vega),
            "buildup": buildup,
        })

    return by_timestamp, list(contract_map.values())


def _aggregate_timestamp(option_rows, futures_price, contract_metadata):
    if futures_price <= 0:
        return np.zeros(len(OPTION_FEATURE_NAMES), dtype=np.float64)

    if not option_rows:
        return np.zeros(len(OPTION_FEATURE_NAMES), dtype=np.float64)

    lower = futures_price * (1.0 - ATM_MONEYNESS_BAND)
    upper = futures_price * (1.0 + ATM_MONEYNESS_BAND)

    eligible_contracts = [
        contract for contract in contract_metadata
        if lower <= contract["strike"] <= upper
    ]

    selected = [
        row for row in option_rows
        if lower <= row["strike"] <= upper
    ]

    if not selected:
        return np.zeros(len(OPTION_FEATURE_NAMES), dtype=np.float64)

    calls = [row for row in selected if row["type"] == "CE"]
    puts = [row for row in selected if row["type"] == "PE"]

    def total(rows, key):
        values = [
            float(row[key])
            for row in rows
            if row[key] is not None and np.isfinite(float(row[key]))
        ]
        return float(sum(values)) if values else 0.0

    ce_oi = total(calls, "oi")
    pe_oi = total(puts, "oi")
    ce_volume = total(calls, "volume")
    pe_volume = total(puts, "volume")

    coverage_ratio = (
        len(selected) / len(eligible_contracts)
        if eligible_contracts else 0.0
    )

    pcr_oi = pe_oi / ce_oi if ce_oi > 0 else 0.0
    pcr_volume = pe_volume / ce_volume if ce_volume > 0 else 0.0

    pcr_oi_reliable = float(
        ce_oi > 0
        and pe_oi > 0
        and coverage_ratio >= PCR_RELIABILITY_MIN_COVERAGE
    )
    pcr_volume_reliable = float(
        ce_volume > 0
        and pe_volume > 0
        and coverage_ratio >= PCR_RELIABILITY_MIN_COVERAGE
    )
    ce_oi_available = float(any(
        row["oi"] is not None and np.isfinite(float(row["oi"]))
        for row in calls
    ))
    pe_oi_available = float(any(
        row["oi"] is not None and np.isfinite(float(row["oi"]))
        for row in puts
    ))

    def average(rows, key):
        return _mean([row[key] for row in rows])

    def oi_weighted(rows, key):
        return _weighted_mean(
            [row[key] for row in rows],
            [row["oi"] for row in rows],
        )

    def proxy_average(rows, index):
        values = [row["buildup"][index] for row in rows]
        return _mean(values)

    feature_values = [
        ce_oi,
        pe_oi,
        pcr_oi,
        ce_volume,
        pe_volume,
        pcr_volume,
        average(calls, "premium_change"),
        average(puts, "premium_change"),
        average(calls, "oi_change"),
        average(puts, "oi_change"),
        oi_weighted(calls, "iv"),
        oi_weighted(puts, "iv"),
        oi_weighted(calls, "delta"),
        oi_weighted(puts, "delta"),
        oi_weighted(calls, "gamma"),
        oi_weighted(puts, "gamma"),
        oi_weighted(calls, "theta"),
        oi_weighted(puts, "theta"),
        oi_weighted(calls, "vega"),
        oi_weighted(puts, "vega"),
        proxy_average(calls, 0),
        proxy_average(calls, 1),
        proxy_average(calls, 2),
        proxy_average(calls, 3),
        proxy_average(puts, 0),
        proxy_average(puts, 1),
        proxy_average(puts, 2),
        proxy_average(puts, 3),
        len(selected),
        len(calls),
        len(puts),
        coverage_ratio,
        1.0,
        _greek_coverage(calls),
        _greek_coverage(puts),
        pcr_oi_reliable,
        pcr_volume_reliable,
        ce_oi_available,
        pe_oi_available,
    ]

    return np.nan_to_num(
        np.asarray(feature_values, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def build_options_aware_datasets(
    symbol,
    timeframe="5m",
    start=None,
    end=None,
):
    """Build separate options-aware datasets for each futures contract.

    Only exact futures/options timestamps are joined. Missing option data is
    represented by zero-valued features and an availability flag of zero.
    No future observations or long-gap forward filling are used.
    """
    if symbol not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {symbol}")

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            "Historical options are currently supported at 5m only."
        )

    futures_datasets = list(
        iter_historical_datasets(
            symbols=[symbol],
            timeframes=[timeframe],
        )
    )

    if not futures_datasets:
        raise OptionsDataUnavailableError(
            f"No historical futures datasets found for {symbol}."
        )

    results = []

    for dataset in futures_datasets:
        timestamps = list(dataset.timestamps)

        if not timestamps:
            continue

        first_timestamp = start or timestamps[0]
        last_timestamp = end or timestamps[-1]

        expiry_date = _select_option_expiry(
            symbol,
            preferred_expiry=dataset.expiry_date,
        )

        option_rows, contract_metadata = _load_option_rows(
            symbol,
            expiry_date,
            first_timestamp,
            last_timestamp,
        )

        option_features = []

        for index, timestamp in enumerate(timestamps):
            futures_price = float(dataset.candles[index, 3])

            exact_rows = option_rows.get(timestamp, [])

            features = _aggregate_timestamp(
                exact_rows,
                futures_price,
                contract_metadata,
            )

            option_features.append(features)

        option_matrix = np.vstack(option_features)

        results.append(
            OptionsAwareDataset(
                symbol=symbol,
                timeframe=timeframe,
                contract_id=dataset.contract_id,
                contract_symbol=dataset.contract_symbol,
                expiry_date=expiry_date,
                timestamps=timestamps,
                futures_candles=np.asarray(
                    dataset.candles,
                    dtype=np.float64,
                ),
                option_features=option_matrix,
                feature_names=OPTION_FEATURE_NAMES,
                metadata={
                    "options_expiry": str(expiry_date),
                    "options_resolution": OPTIONS_RESOLUTION,
                    "moneyness_band": ATM_MONEYNESS_BAND,
                    "pcr_reliability_min_coverage": PCR_RELIABILITY_MIN_COVERAGE,
                    "available_option_contracts": len(contract_metadata),
                    "historical_expiry_count": 1,
                    "timestamp_join": "exact",
                    "missing_options_policy": "zero_features_with_flag",
                    "participant_direction": (
                        "not directly observable; buildup fields are "
                        "option premium/OI-derived proxies"
                    ),
                },
            )
        )

    return results
