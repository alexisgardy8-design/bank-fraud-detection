import numpy as np
import pytest

from src.evaluate import best_threshold, compute_metrics, top_k_metrics, total_cost

# Five transactions, two frauds (100 and 40).
Y = [1, 0, 1, 0, 0]
AMOUNTS = [100, 30, 40, 20, 10]
SCORES = [0.9, 0.8, 0.3, 0.2, 0.1]


def test_total_cost_by_hand():
    # Alerts on rows 0 and 1: the fraud of 40 is missed, two alerts at 5 each.
    assert total_cost(Y, [1, 1, 0, 0, 0], AMOUNTS, review_cost=5) == 40 + 2 * 5
    assert total_cost(Y, [0, 0, 0, 0, 0], AMOUNTS, review_cost=5) == 140
    assert total_cost(Y, [1, 1, 1, 1, 1], AMOUNTS, review_cost=5) == 25


def test_best_threshold_by_hand():
    # Costs after 0, 1, 2, 3, 4, 5 alerts: 140, 45, 50, 15, 20, 25.
    threshold, curve = best_threshold(Y, SCORES, AMOUNTS, review_cost=5)
    assert curve["cost"].tolist() == [140, 45, 50, 15, 20, 25]
    assert threshold == 0.3


def test_best_threshold_moves_with_the_review_cost():
    # At 25 per alert, two extra reviews (50) cost more than the fraud of 40.
    threshold, _ = best_threshold(Y, SCORES, AMOUNTS, review_cost=25)
    assert threshold == 0.9


def test_best_threshold_can_choose_no_alert():
    threshold, _ = best_threshold(Y, SCORES, AMOUNTS, review_cost=1000)
    assert threshold == np.inf


def test_best_threshold_flags_equal_scores_together():
    _, curve = best_threshold([1, 0, 0], [0.5, 0.5, 0.1], [50, 1, 1], review_cost=5)
    assert curve["alerts"].tolist() == [0, 2, 3]
    assert curve["cost"].tolist() == [50, 10, 15]


def test_top_100_by_hand():
    # 200 transactions, 8 frauds: 6 in the 100 highest scores, 2 below.
    scores = np.arange(200, 0, -1)
    y = np.zeros(200, dtype=int)
    y[[0, 10, 20, 30, 40, 99, 100, 150]] = 1
    result = top_k_metrics(y, scores, k=100, seed=0)
    assert result["precision_top_k"] == pytest.approx(6 / 100)
    assert result["recall_top_k"] == pytest.approx(6 / 8)


def test_compute_metrics_by_hand():
    # Threshold 0.5: one fraud found, one false alert, one fraud missed.
    m = compute_metrics(Y, SCORES, AMOUNTS, 0.5, review_cost=5, top_k=2, seed=0, is_probability=True)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    # Average precision: 1/2 x precision 1 (rank 1) + 1/2 x precision 2/3 (rank 3).
    assert m["pr_auc"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert m["fraud_amount_detected"] == pytest.approx(100 / 140)
    assert m["total_cost"] == 50
    assert m["brier"] == pytest.approx((0.01 + 0.64 + 0.49 + 0.04 + 0.01) / 5)
