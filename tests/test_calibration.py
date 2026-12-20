"""Calibration maths on known inputs."""
import numpy as np

from src.calibration import brier_score, expected_calibration_error, reliability_curve


def test_brier_extremes_and_known():
    assert brier_score(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert brier_score(np.array([0.5, 0.5]), np.array([1, 0])) == 0.25


def test_ece_zero_for_perfect_bins():
    # 10 alerts scored 0.05, all clean -> bin mean 0.05, observed 0 -> ECE 0.05
    ece = expected_calibration_error(np.full(10, 0.05), np.zeros(10))
    assert abs(ece - 0.05) < 1e-9


def test_ece_on_confident_hits():
    ece = expected_calibration_error(np.full(10, 0.95), np.ones(10))
    assert abs(ece - 0.05) < 1e-9


def test_reliability_curve_counts_and_bins():
    scores = np.array([0.05, 0.06, 0.55, 0.95])
    labels = np.array([0, 0, 1, 1])
    curve = reliability_curve(scores, labels, n_bins=10)
    by_lo = {row["bin_lo"]: row for row in curve}
    assert by_lo[0.0]["n"] == 2
    assert by_lo[0.5]["n"] == 1
    assert by_lo[0.9]["n"] == 1
    assert by_lo[0.5]["observed_rate"] == 1.0
