"""Predictor models — threshold baseline and logistic regression.

Features (computed from a 15-candle 1-min window with EMA weights, 5-min half-life):
  - direction_ratio:    weighted "above ref" ratio                       (current model uses only this)
  - z_mean:             weighted mean of (close - ref) / ref              (#3 magnitude)
  - volume_imbalance:   (vol_above - vol_below) / vol_total               (#4 volume)
  - range_mean:         weighted mean of (high - low) / ref               (volatility regime)

Models:
  - BaselineThreshold:  OVER iff direction_ratio > 0.5  (matches the live TUI)
  - LogisticModel:      logistic regression over all 4 features          (#5)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ("direction_ratio", "z_mean", "volume_imbalance", "range_mean")


@dataclass
class Sample:
    """One 15-min period worth of data, ready for prediction."""
    closes: list[float]
    volumes: list[float]
    highs: list[float]
    lows: list[float]
    reference: float            # CL @ period_start
    cl_at_lock: float           # CL @ lock_ts (boundary + 600s)
    actual_close: float         # CL @ period_end
    boundary_unix: int          # period start, for splitting/reporting
    features: dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> int:
        """Whole-period sign: CL@end > CL@start."""
        return 1 if self.actual_close > self.reference else 0

    @property
    def residual_label(self) -> int:
        """Post-lock sign: CL@end > CL@lock. Tests prediction of the unknown
        portion only — the 5 minutes that haven't happened yet at lock time."""
        return 1 if self.actual_close > self.cl_at_lock else 0

    @property
    def naive_pred(self) -> int:
        """Trivial baseline: at lock time, predict 'UP' if price has moved up
        from start to lock. Captures realized state with no model at all."""
        return 1 if self.cl_at_lock > self.reference else 0

    @property
    def actual_direction(self) -> str:
        if self.actual_close > self.reference:
            return "OVER"
        if self.actual_close < self.reference:
            return "UNDER"
        return "FLAT"


def compute_features(s: Sample, halflife: float = 5.0) -> dict[str, float]:
    n = len(s.closes)
    weights = [math.pow(0.5, ((n - 1) - i) / halflife) for i in range(n)]
    w_sum = sum(weights)

    w_above = sum(w for w, c in zip(weights, s.closes) if c > s.reference)
    w_below = sum(w for w, c in zip(weights, s.closes) if c < s.reference)
    direction_ratio = (
        w_above / (w_above + w_below) if (w_above + w_below) else 0.5
    )

    ref = s.reference if s.reference != 0 else 1.0
    z_values = [(c - s.reference) / ref for c in s.closes]
    z_mean = sum(w * z for w, z in zip(weights, z_values)) / w_sum

    v_above = sum(
        w * v for w, c, v in zip(weights, s.closes, s.volumes) if c > s.reference
    )
    v_below = sum(
        w * v for w, c, v in zip(weights, s.closes, s.volumes) if c < s.reference
    )
    v_total = sum(w * v for w, v in zip(weights, s.volumes))
    volume_imbalance = (v_above - v_below) / v_total if v_total else 0.0

    range_values = [(h - l) / ref for h, l in zip(s.highs, s.lows)]
    range_mean = sum(w * r for w, r in zip(weights, range_values)) / w_sum

    return {
        "direction_ratio": direction_ratio,
        "z_mean": z_mean,
        "volume_imbalance": volume_imbalance,
        "range_mean": range_mean,
    }


# --- Models ---------------------------------------------------------------


class BaselineThreshold:
    """Current strategy — OVER if direction_ratio > 0.5, else UNDER."""

    name = "baseline-threshold"

    def fit(self, samples: list[Sample]) -> None:
        pass  # nothing to learn

    def predict_proba(self, sample: Sample) -> float:
        # Map direction_ratio directly to a probability.
        return sample.features["direction_ratio"]


class LogisticModel:
    """Logistic regression on all 4 features. L2-regularized.

    `label_attr` selects which label to fit: 'label' (whole-period sign) or
    'residual_label' (post-lock sign). The residual variant is the diagnostic
    that isolates predictive skill from realized-state observation.
    """

    def __init__(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        label_attr: str = "label",
    ):
        self.feature_names = feature_names
        self.label_attr = label_attr
        self.name = f"logistic-{label_attr}"
        self.scaler: StandardScaler | None = None
        self.model: LogisticRegression | None = None

    def _matrix(self, samples: list[Sample]) -> np.ndarray:
        return np.array(
            [[s.features[f] for f in self.feature_names] for s in samples]
        )

    def _labels(self, samples: list[Sample]) -> np.ndarray:
        return np.array([getattr(s, self.label_attr) for s in samples])

    def fit(self, samples: list[Sample]) -> None:
        X = self._matrix(samples)
        y = self._labels(samples)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.model = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced"
        )
        self.model.fit(Xs, y)

    def predict_proba(self, sample: Sample) -> float:
        assert self.model is not None and self.scaler is not None
        X = self._matrix([sample])
        Xs = self.scaler.transform(X)
        return float(self.model.predict_proba(Xs)[0, 1])

    def coefficients(self) -> dict[str, float]:
        assert self.model is not None
        return dict(zip(self.feature_names, self.model.coef_[0].tolist()))


# --- Evaluation -----------------------------------------------------------


def evaluate(predictor, samples: list[Sample]) -> dict:
    """Return summary stats: hit rate overall + by confidence bucket."""
    if not samples:
        return {"total": 0}
    correct = 0
    by_bucket: dict[tuple[float, float], list[bool]] = {}
    bucket_edges = [(0.00, 0.15), (0.15, 0.30), (0.30, 0.50),
                    (0.50, 0.70), (0.70, 0.85), (0.85, 1.01)]
    for b in bucket_edges:
        by_bucket[b] = []
    by_predicted: dict[str, list[bool]] = {"OVER": [], "UNDER": []}
    for s in samples:
        p = predictor.predict_proba(s)
        predicted = 1 if p >= 0.5 else 0
        hit = predicted == s.label
        if hit:
            correct += 1
        for lo, hi in bucket_edges:
            if lo <= p < hi:
                by_bucket[(lo, hi)].append(hit)
                break
        by_predicted["OVER" if predicted == 1 else "UNDER"].append(hit)
    total = len(samples)
    return {
        "total": total,
        "hits": correct,
        "hit_rate": correct / total,
        "by_bucket": {b: (sum(v), len(v)) for b, v in by_bucket.items() if v},
        "by_predicted": {k: (sum(v), len(v)) for k, v in by_predicted.items() if v},
    }
