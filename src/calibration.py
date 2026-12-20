"""Score calibration: Brier, ECE and a reliability curve."""
from __future__ import annotations

import numpy as np


def brier_score(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(np.mean((s - y) ** 2))


def reliability_curve(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> list[dict]:
    """One row per probability bin: mean predicted vs observed fraud rate."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (s >= lo) & (s < hi if i < n_bins - 1 else s <= hi)
        if mask.sum() == 0:
            continue
        out.append(
            {
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "n": int(mask.sum()),
                "mean_score": round(float(s[mask].mean()), 4),
                "observed_rate": round(float(y[mask].mean()), 4),
            }
        )
    return out


def expected_calibration_error(
    scores: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return 0.0
    curve = reliability_curve(s, labels, n_bins)
    return float(
        sum(row["n"] / n * abs(row["observed_rate"] - row["mean_score"]) for row in curve)
    )
