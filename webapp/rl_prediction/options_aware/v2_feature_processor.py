"""Training-only feature processor for options-aware PPO v2 (89 features)."""

import numpy as np

from rl_prediction.data.options_aware_v2_dataset import V2_FEATURE_NAMES


def _indices(names):
    return tuple(V2_FEATURE_NAMES.index(name) for name in names)


class OptionsAwareV2FeatureProcessor:
    """Domain-aware transforms followed by training-only robust scaling."""

    VERSION = "2.0"
    FEATURE_COUNT = len(V2_FEATURE_NAMES)

    BINARY_COLUMNS = _indices((
        "fut_oi_available",
        "index_available",
        "index_volume_available",
        "fut_fresh_long_buildup",
        "fut_fresh_short_buildup",
        "fut_fresh_short_covering",
        "fut_fresh_long_unwinding",
        "next_fut_available",
        "ce_long_buildup_proxy",
        "ce_short_buildup_proxy",
        "ce_short_covering_proxy",
        "ce_long_unwinding_proxy",
        "pe_long_buildup_proxy",
        "pe_short_buildup_proxy",
        "pe_short_covering_proxy",
        "pe_long_unwinding_proxy",
        "option_data_available",
        "pcr_oi_reliable",
        "pcr_volume_reliable",
        "ce_oi_available",
        "pe_oi_available",
        "pcr_oi_bullish_flag",
        "above_ce_wall_flag",
        "below_pe_wall_flag",
        "rsi_overbought_80",
        "rsi_oversold_20",
        "bullish_candle_pattern_vol",
        "bearish_candle_pattern_vol",
    ))

    SIGNED_UNIT_COLUMNS = _indices((
        "supertrend_dir",
    ))

    LOG_COLUMNS = _indices((
        "fut_volume",
        "fut_oi",
        "ce_oi",
        "pe_oi",
        "pcr_oi",
        "ce_volume",
        "pe_volume",
        "pcr_volume",
        "option_contract_count",
        "ce_contract_count",
        "pe_contract_count",
    ))

    def __init__(self, clip_value=8.0, minimum_iqr=1e-6):
        if clip_value <= 0 or minimum_iqr <= 0:
            raise ValueError("clip_value and minimum_iqr must be positive.")
        self.clip_value = float(clip_value)
        self.minimum_iqr = float(minimum_iqr)
        self.median_ = None
        self.scale_ = None
        self.feature_count_ = None
        self.fitted_ = False

    @classmethod
    def _validate_matrix(cls, values):
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != cls.FEATURE_COUNT:
            raise ValueError(
                f"Expected a 2D matrix with {cls.FEATURE_COUNT} columns."
            )
        if matrix.shape[0] == 0:
            raise ValueError("Feature matrix cannot be empty.")
        if not np.isfinite(matrix).all():
            raise ValueError("Feature matrix contains NaN or infinity.")
        return matrix.copy()

    def _domain_transform(self, values):
        matrix = self._validate_matrix(values)
        close = matrix[:, 3].copy()
        if np.any(close <= 0):
            raise ValueError("Futures close prices must be positive.")

        matrix[:, 0] = matrix[:, 0] / close - 1.0
        matrix[:, 1] = matrix[:, 1] / close - 1.0
        matrix[:, 2] = matrix[:, 2] / close - 1.0

        close_ret = np.zeros(len(close), dtype=np.float64)
        if len(close) > 1:
            close_ret[1:] = close[1:] / close[:-1] - 1.0
        matrix[:, 3] = close_ret

        for col in self.LOG_COLUMNS:
            if np.any(matrix[:, col] < 0):
                raise ValueError(f"Negative value in log column {col}.")
            matrix[:, col] = np.log1p(matrix[:, col])

        for col in self.BINARY_COLUMNS:
            matrix[:, col] = np.clip(matrix[:, col], 0.0, 1.0)

        for col in self.SIGNED_UNIT_COLUMNS:
            matrix[:, col] = np.clip(matrix[:, col], -1.0, 1.0)

        if not np.isfinite(matrix).all():
            raise ValueError("Domain transform produced non-finite values.")
        return matrix

    def fit(self, training_values):
        transformed = self._domain_transform(training_values)
        self.feature_count_ = transformed.shape[1]
        self.median_ = np.median(transformed, axis=0)
        q25 = np.percentile(transformed, 25, axis=0)
        q75 = np.percentile(transformed, 75, axis=0)
        self.scale_ = np.maximum(q75 - q25, self.minimum_iqr)

        for col in self.BINARY_COLUMNS + self.SIGNED_UNIT_COLUMNS:
            self.median_[col] = 0.0
            self.scale_[col] = 1.0

        self.fitted_ = True
        return self

    def transform(self, values):
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")

        transformed = self._domain_transform(values)
        if transformed.shape[1] != self.feature_count_:
            raise ValueError("Feature count differs from fitted schema.")

        scaled = (transformed - self.median_) / self.scale_
        scaled = np.clip(scaled, -self.clip_value, self.clip_value)

        for col in self.BINARY_COLUMNS + self.SIGNED_UNIT_COLUMNS:
            scaled[:, col] = transformed[:, col]

        result = scaled.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Scaled features contain non-finite values.")
        return result

    def fit_transform(self, training_values):
        self.fit(training_values)
        return self.transform(training_values)

    def get_state(self):
        if not self.fitted_:
            raise RuntimeError("Processor has not been fitted.")
        return {
            "version": self.VERSION,
            "clip_value": self.clip_value,
            "minimum_iqr": self.minimum_iqr,
            "feature_count": self.feature_count_,
            "feature_names": list(V2_FEATURE_NAMES),
            "median": self.median_.tolist(),
            "scale": self.scale_.tolist(),
        }

    @classmethod
    def from_state(cls, state):
        if state.get("version") != cls.VERSION:
            raise ValueError("Unsupported v2 feature processor version.")
        proc = cls(
            clip_value=state["clip_value"],
            minimum_iqr=state["minimum_iqr"],
        )
        median = np.asarray(state["median"], dtype=np.float64)
        scale = np.asarray(state["scale"], dtype=np.float64)
        if median.shape != (cls.FEATURE_COUNT,) or scale.shape != (cls.FEATURE_COUNT,):
            raise ValueError("Invalid saved v2 scaler dimensions.")
        if not np.isfinite(median).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid saved v2 scaler values.")
        proc.median_ = median
        proc.scale_ = scale
        proc.feature_count_ = cls.FEATURE_COUNT
        proc.fitted_ = True
        return proc
