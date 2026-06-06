"""Anomaly detection on the toxicity stream.

Default detector is a deterministic robust z-score using the median and MAD
(median absolute deviation), which is resistant to the very spikes we want to
flag and needs no training. When scikit-learn is installed an Isolation Forest
variant is available via :meth:`AnomalyDetector.fit_isolation_forest`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# 1.4826 makes MAD a consistent estimator of stdev for normal data.
_MAD_SCALE = 1.4826


class AnomalyDetector:
    """Robust streaming anomaly detector for a scalar toxicity series."""

    def __init__(self, z_threshold: float = 3.0, min_samples: int = 20) -> None:
        if z_threshold <= 0:
            raise ValueError("z_threshold must be positive")
        self._z = z_threshold
        self._min = min_samples
        self._iforest: object | None = None

    def robust_z(self, series: FloatArray) -> float:
        """Robust z-score of the latest value via median/MAD.

        Returns 0.0 when there are too few samples or MAD is zero.
        """
        series = np.asarray(series, dtype=np.float64)
        if series.size < self._min:
            return 0.0
        median = float(np.median(series))
        mad = float(np.median(np.abs(series - median)))
        if mad <= 0.0:
            # Fall back to stdev if the series is highly discretised.
            sigma = float(np.std(series))
            if sigma <= 0.0:
                return 0.0
            return (float(series[-1]) - float(np.mean(series))) / sigma
        return (float(series[-1]) - median) / (_MAD_SCALE * mad)

    def is_anomaly(self, series: FloatArray) -> bool:
        """True if the latest value exceeds the robust-z threshold (upper tail)."""
        return self.robust_z(series) > self._z

    def fit_isolation_forest(self, features: FloatArray) -> bool:  # pragma: no cover - sklearn
        """Optionally fit an Isolation Forest if scikit-learn is present.

        Args:
            features: 2-D array ``(n_samples, n_features)``.

        Returns:
            True if the model was fit, False if sklearn is unavailable.
        """
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            return False
        model = IsolationForest(random_state=0, contamination="auto")
        model.fit(np.asarray(features, dtype=np.float64))
        self._iforest = model
        return True

    def iforest_is_anomaly(self, feature_row: FloatArray) -> bool:  # pragma: no cover - sklearn
        """Score a single feature row with the fitted Isolation Forest."""
        if self._iforest is None:
            raise RuntimeError("isolation forest not fitted")
        row = np.asarray(feature_row, dtype=np.float64).reshape(1, -1)
        return bool(self._iforest.predict(row)[0] == -1)  # type: ignore[attr-defined]
