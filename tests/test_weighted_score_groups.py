import numpy as np
import pytest

from reliable_marketing.metrics import calibration_bins, evaluate_binary_scores, topk_metrics


def test_cutoffs_share_the_same_tie_order_as_single_cutoff_metrics():
    labels = np.array([0, 1, 0, 1] * 31)
    scores = np.array([0.9, 0.9, 0.9, 0.1] * 31)
    weights = np.arange(1, len(labels) + 1, dtype=float)
    row = evaluate_binary_scores("tied", labels, scores, weights, labels, scores, weights)
    order = np.argsort(-scores)
    for pct in (0.01, 0.05, 0.10, 0.20):
        prefix = order[:int(np.ceil(len(labels) * pct))]
        tp = (weights[prefix] * labels[prefix]).sum()
        expected = tp / weights[prefix].sum(), tp / (weights * labels).sum()
        assert topk_metrics(labels, scores, weights, pct)[:2] == expected
        assert row[f"Precision@Top{int(100 * pct)}_w"] == expected[0]
        assert row[f"Recall@Top{int(100 * pct)}_w"] == expected[1]


def test_calibration_keeps_empty_bins_and_zero_mass_errors():
    bins = calibration_bins([1, 0, 1], [1, 0, 0], [3, 4, 1], n_bins=3)
    assert bins["n"].tolist() == [2, 0, 1]
    assert bins["observed_positive_rate"].iloc[0] == 0.2
    assert np.isnan(bins["observed_positive_rate"].iloc[1])
    assert bins["observed_positive_rate"].iloc[-1] == 1
    with pytest.raises(ZeroDivisionError):
        calibration_bins([0, 1], [0, 1], [1, 0])
