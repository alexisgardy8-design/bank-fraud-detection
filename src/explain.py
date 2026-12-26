"""Explain the selected model: SHAP values and error analysis."""

import numpy as np
import pandas as pd
import shap

from src.features import make_features


def shap_values(pipeline, X_background, X, seed):
    """Compute SHAP values for the classifier at the end of the pipeline.

    The classifier sees scaled data, so the same scaling is applied first. SHAP
    picks the exact method for linear models and for trees.
    """
    scale, classifier = pipeline.named_steps["scale"], pipeline.named_steps["model"]
    masker = shap.maskers.Independent(scale.transform(X_background), max_samples=len(X_background))
    explanation = shap.Explainer(classifier, masker, seed=seed)(scale.transform(X))
    if explanation.values.ndim == 3:  # some models return one column per class
        explanation = explanation[:, :, 1]
    return explanation


def explain_model(pipeline, train, test, settings):
    """Explain every test fraud and a random sample of legitimate transactions."""
    seed = settings["seed"]
    background = train.sample(settings["shap"]["background_rows"], random_state=seed)
    legitimate = test[test["Class"] == 0].sample(settings["shap"]["legitimate_rows"], random_state=seed)
    rows = pd.concat([test[test["Class"] == 1], legitimate])
    explanation = shap_values(pipeline, make_features(background), make_features(rows), seed)
    return explanation, rows


def shap_table(explanation, rows, outcome):
    """Average SHAP values: overall importance, then caught and missed frauds."""
    values = pd.DataFrame(explanation.values, columns=explanation.feature_names, index=rows.index)
    group = outcome.loc[rows.index]
    table = pd.DataFrame({
        "mean_abs_shap": values.abs().mean(),
        "caught_frauds": values[group == "caught fraud"].mean(),
        "missed_frauds": values[group == "missed fraud"].mean(),
    })
    return table.sort_values("mean_abs_shap", ascending=False).rename_axis("feature").reset_index()


def label_outcomes(y, scores, threshold):
    """Name what happened to each transaction at the chosen threshold."""
    alerts = np.asarray(scores) >= threshold
    fraud = y == 1
    outcome = np.select(
        [fraud & alerts, fraud & ~alerts, ~fraud & alerts],
        ["caught fraud", "missed fraud", "false alert"], "legitimate, no alert")
    return pd.Series(outcome, index=y.index)


def error_table(test, scores, outcome):
    """Describe amounts and score ranks of each type of outcome."""
    rank = pd.Series(-np.asarray(scores), index=test.index).rank(method="first")
    rows = []
    for name in ["caught fraud", "missed fraud", "false alert"]:
        mask = outcome == name
        amounts = test.loc[mask, "Amount"]
        rows.append({
            "outcome": name, "transactions": int(mask.sum()), "total_amount": amounts.sum(),
            "median_amount": amounts.median(), "max_amount": amounts.max(),
            "median_rank": rank[mask].median(),
        })
    return pd.DataFrame(rows)
