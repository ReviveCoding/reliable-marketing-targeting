"""Regression coverage for ranking thresholds and calibration bins."""

import pytest

from reliable_marketing.metrics import best_f1_threshold, calibration_bins, expected_calibration_error


def test_best_f1_threshold_returns_observed_optimal_cutoff() -> None:
    assert best_f1_threshold([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == pytest.approx(0.8)


def test_calibration_bins_include_exact_probability_one() -> None:
    table = calibration_bins([0, 1], [0.0, 1.0], n_bins=2)
    assert table["n"].tolist() == [1, 1]
    assert expected_calibration_error([0, 1], [0.0, 1.0], n_bins=2) == pytest.approx(0.0)


@pytest.mark.parametrize("weights", [None, [1, 2, 4, 8]])
def test_trapezoid_preserves_order_at_equal_recall(weights) -> None:
    from reliable_marketing.metrics import pr_auc_trapezoid

    assert pr_auc_trapezoid([1, 1, 0, 0], [0.9, 0.8, 0.7, 0.6], weights) == pytest.approx(1.0)
    assert pr_auc_trapezoid([1, 1, 0, 0], [0.9, 0.9, 0.7, 0.6], weights) == pytest.approx(1.0)
