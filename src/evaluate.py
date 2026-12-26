"""Metrics, costs, thresholds, confidence intervals and the final choice."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def total_cost(y, alerts, amounts, review_cost):
    """Cost for the bank: amount of the missed frauds + review of every alert."""
    y, alerts, amounts = np.asarray(y), np.asarray(alerts), np.asarray(amounts)
    missed = (y == 1) & (alerts == 0)
    return float(amounts[missed].sum() + review_cost * alerts.sum())


def best_threshold(y, scores, amounts, review_cost):
    """Return the threshold with the lowest cost, and the cost curve.

    Transactions are sorted from most to least suspicious. Going down the list,
    each step adds one alert and recovers the amount of the fraud, if it is one.
    An infinite threshold means "no alert at all", which is always allowed.
    """
    y, scores, amounts = np.asarray(y), np.asarray(scores), np.asarray(amounts)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    fraud_amounts = (amounts * y)[order]
    alerts = np.arange(1, len(y) + 1)
    costs = fraud_amounts.sum() - np.cumsum(fraud_amounts) + review_cost * alerts

    # Equal scores are flagged together: only the last one of each group is a real cut.
    is_cut = np.append(sorted_scores[1:] != sorted_scores[:-1], True)
    thresholds = np.append(np.inf, sorted_scores[is_cut])
    alerts = np.append(0, alerts[is_cut])
    costs = np.append(fraud_amounts.sum(), costs[is_cut])
    return float(thresholds[costs.argmin()]), {
        "threshold": thresholds, "alerts": alerts, "cost": costs,
    }


def top_k_metrics(y, scores, k, seed):
    """Precision and recall among the k most suspicious transactions.

    Ties are broken at random with a fixed seed, so that a constant score is not
    helped or hurt by the order of the rows.
    """
    y, scores = np.asarray(y), np.asarray(scores)
    shuffled = np.random.default_rng(seed).permutation(len(y))
    top = shuffled[np.argsort(-scores[shuffled], kind="stable")][:k]
    found = y[top].sum()
    return {"precision_top_k": found / len(top), "recall_top_k": found / y.sum()}


def compute_metrics(y, scores, amounts, threshold, review_cost, top_k, seed, is_probability):
    """Compute every metric of the benchmark for one model on one split."""
    y, scores, amounts = np.asarray(y), np.asarray(scores), np.asarray(amounts)
    alerts = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, alerts, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "threshold": threshold,
        "precision": precision_score(y, alerts, zero_division=0),
        "recall": recall_score(y, alerts),
        "f1": fbeta_score(y, alerts, beta=1, zero_division=0),
        "f2": fbeta_score(y, alerts, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y, alerts),
        "accuracy": accuracy_score(y, alerts),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        **top_k_metrics(y, scores, top_k, seed),
        "fraud_amount_detected": amounts[(y == 1) & (alerts == 1)].sum() / amounts[y == 1].sum(),
        "total_cost": total_cost(y, alerts, amounts, review_cost),
        "brier": brier_score_loss(y, scores) if is_probability else np.nan,
    }


def bootstrap_pr_auc(y, scores_by_model, n_draws, seed):
    """Recompute the PR-AUC of every model on resampled versions of the split.

    All models see the same draws, so their differences can be compared draw by
    draw. Rows are sorted once and a draw only changes how often each one counts,
    which is much faster than calling scikit-learn thousands of times.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    prepared = {}
    for name, scores in scores_by_model.items():
        order = np.argsort(-np.asarray(scores), kind="stable")
        sorted_scores = np.asarray(scores)[order]
        last_of_group = np.append(sorted_scores[1:] != sorted_scores[:-1], True)
        prepared[name] = (order, y[order], last_of_group)

    draws = {name: np.empty(n_draws) for name in scores_by_model}
    for i in range(n_draws):
        counts = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        for name, (order, sorted_y, last_of_group) in prepared.items():
            sorted_counts = counts[order]
            alerts = np.cumsum(sorted_counts)[last_of_group]
            found = np.cumsum(sorted_counts * sorted_y)[last_of_group]
            precision = found / np.maximum(alerts, 1)
            draws[name][i] = np.sum(np.diff(found, prepend=0) * precision) / found[-1]
    return draws


def interval(values, confidence):
    """Return the bounds holding the central share of the bootstrap values."""
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def compare_to(reference, pr_auc, draws, confidence):
    """Compare one model with all the others: PR-AUC gap and its interval."""
    rows = []
    for name in pr_auc:
        if name == reference:
            continue
        low, high = interval(draws[reference] - draws[name], confidence)
        rows.append({
            "reference": reference, "other": name,
            "gap": pr_auc[reference] - pr_auc[name], "gap_low": low, "gap_high": high,
            "clear_difference": low > 0 or high < 0,
        })
    return rows


def choose_model(pr_auc, comparisons_with_leader, complexity):
    """Apply the selection rule, written before any result was known.

    Start from the best PR-AUC on validation. Keep every model whose gap with it
    is not clear, then take the simplest one. PR-AUC breaks ties.
    """
    leader = max(pr_auc, key=pr_auc.get)
    not_worse = [row["other"] for row in comparisons_with_leader if not row["clear_difference"]]
    return min([leader, *not_worse], key=lambda name: (complexity[name], -pr_auc[name]))
