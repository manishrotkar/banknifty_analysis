"""Training-only feature transformation for options-aware PPO.

Uses NumPy only. Fit on training observations, then reuse unchanged
for validation and inference to prevent data leakage.
"""

import numpy as np


class OptionsAwareFeatureProcessor:
    """Domain-aware transforms followed by robust scaling."""

    VERSION = "1.0"

    # Binary columns in the combined 52-column input.
    BINARY_COLUMNS = (
        6, 11, 12,                  # Futures/index availability
        33, 34, 35, 36, 37, 38, 39, 40,  # CE/PE buildup proxies
        45, 48, 49, 50, 51,                # Options availability/reliability
    )

    # Non-negative quantity columns transformed with log1p.
    LOG_COLUMNS = (
        4, 5,                       # Futures volume and OI
        13, 14, 16, 17,             # CE/PE OI and volume
        41, 42, 43,                 # Option contract counts
    )

    def __init__(self, clip_value=8.0, minimum_iqr=1e-6):
        if clip_value <= 0:
            raise ValueError("clip_value must be positive.")
        if minimum_iqr <= 0:
            raise ValueError("minimum_iqr must be positive.")

        self.clip_value = float(clip_value)
        self.minimum_iqr = float(minimum_iqr)
        self.median_ = None
        self.scale_ = None
        self.feature_count_ = None
        self.fitted_ = False

    @staticmethod
    def _validate_matrix(values):
        matrix = np.asarray(values, dtype=np.float64)

        if matrix.ndim != 2 or matrix.shape[1] != 52:
            raise ValueError(
                "Expected a 2D matrix with exactly 52 columns "
                "(13 futures/index + 39 options features)."
            )

        if matrix.shape[0] == 0:
            raise ValueError("Feature matrix cannot be empty.")

        if not np.isfinite(matrix).all():
            raise ValueError("Feature matrix contains NaN or infinity.")

        return matrix.copy()

    def _domain_transform(self, values):
        matrix = self._validate_matrix(values)

        # Convert OHLC levels into relative price features.
        close = matrix[:, 3].copy()
        if np.any(close <= 0):
            raise ValueError("Futures close prices must be positive.")

        matrix[:, 0] = matrix[:, 0] / close - 1.0
        matrix[:, 1] = matrix[:, 1] / close - 1.0
        matrix[:, 2] = matrix[:, 2] / close - 1.0

        # Close-to-close return; first observation has no prior close.
        close_return = np.zeros(len(close), dtype=np.float64)
        if len(close) > 1:
            close_return[1:] = close[1:] / close[:-1] - 1.0
        matrix[:, 3] = close_return

        # Log quantities; reject negative values rather than hiding errors.
        for column in self.LOG_COLUMNS:
            if np.any(matrix[:, column] < 0):
                raise ValueError(
                    f"Negative quantity in feature column {column}."
                )
            matrix[:, column] = np.log1p(matrix[:, column])

        # PCR values are non-negative ratios. Log transform reduces
        # the influence of extreme ratios without discarding raw data.
        for column in (15, 18):
            if np.any(matrix[:, column] < 0):
                raise ValueError(
                    f"Negative PCR value in feature column {column}."
                )
            matrix[:, column] = np.log1p(matrix[:, column])

        # Availability and reliability indicators remain binary.
        for column in self.BINARY_COLUMNS:
            matrix[:, column] = np.clip(matrix[:, column], 0.0, 1.0)

        if not np.isfinite(matrix).all():
            raise ValueError("Domain transformation produced non-finite values.")

        return matrix

    def fit(self, training_values):
        """Fit robust statistics using training observations only."""
        transformed = self._domain_transform(training_values)

        self.feature_count_ = transformed.shape[1]
        self.median_ = np.median(transformed, axis=0)

        q25 = np.percentile(transformed, 25, axis=0)
        q75 = np.percentile(transformed, 75, axis=0)
        iqr = q75 - q25

        self.scale_ = np.maximum(iqr, self.minimum_iqr)

        # Binary flags bypass robust scaling.
        for column in self.BINARY_COLUMNS:
            self.median_[column] = 0.0
            self.scale_[column] = 1.0

        self.fitted_ = True
        return self

    def transform(self, values):
        """Transform data using previously fitted training statistics."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")

        transformed = self._domain_transform(values)

        if transformed.shape[1] != self.feature_count_:
            raise ValueError("Feature count differs from fitted schema.")

        scaled = (transformed - self.median_) / self.scale_
        scaled = np.clip(
            scaled,
            -self.clip_value,
            self.clip_value,
        )

        for column in self.BINARY_COLUMNS:
            scaled[:, column] = transformed[:, column]

        result = scaled.astype(np.float32)

        if not np.isfinite(result).all():
            raise ValueError("Scaled features contain non-finite values.")

        return result

    def fit_transform(self, training_values):
        self.fit(training_values)
        return self.transform(training_values)

    def get_state(self):
        """Return serializable scaler state for model artifact storage."""
        if not self.fitted_:
            raise RuntimeError("Processor has not been fitted.")

        return {
            "version": self.VERSION,
            "clip_value": self.clip_value,
            "minimum_iqr": self.minimum_iqr,
            "feature_count": self.feature_count_,
            "median": self.median_.tolist(),
            "scale": self.scale_.tolist(),
            "binary_columns": list(self.BINARY_COLUMNS),
            "log_columns": list(self.LOG_COLUMNS),
        }

    @classmethod
    def from_state(cls, state):
        """Restore a fitted processor from saved state."""
        if state.get("version") != cls.VERSION:
            raise ValueError("Unsupported feature processor version.")

        processor = cls(
            clip_value=state["clip_value"],
            minimum_iqr=state["minimum_iqr"],
        )

        median = np.asarray(state["median"], dtype=np.float64)
        scale = np.asarray(state["scale"], dtype=np.float64)

        if median.shape != (52,) or scale.shape != (52,):
            raise ValueError("Invalid saved scaler dimensions.")

        if not np.isfinite(median).all() or not np.isfinite(scale).all():
            raise ValueError("Saved scaler contains non-finite values.")

        if np.any(scale <= 0):
            raise ValueError("Saved scaler has non-positive scale values.")

        processor.median_ = median
        processor.scale_ = scale
        processor.feature_count_ = 52
        processor.fitted_ = True

        return processor
