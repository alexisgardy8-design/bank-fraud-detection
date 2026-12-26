import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explain import error_table, label_outcomes, shap_values


def test_outcomes_and_error_table_by_hand():
    test = pd.DataFrame({"Class": [1, 1, 0, 0], "Amount": [100.0, 40.0, 30.0, 20.0]})
    scores = [0.9, 0.2, 0.8, 0.1]
    outcome = label_outcomes(test["Class"], scores, threshold=0.5)
    assert outcome.tolist() == ["caught fraud", "missed fraud", "false alert", "legitimate, no alert"]
    table = error_table(test, scores, outcome).set_index("outcome")
    assert table.loc["missed fraud", "total_amount"] == 40
    assert table.loc["missed fraud", "median_rank"] == 3
    assert table.loc["false alert", "median_rank"] == 2


def test_shap_values_add_up_to_the_model_score():
    X = pd.DataFrame({"a": [0.0, 1, 2, 3, 4, 5], "b": [1.0, 0, 1, 0, 1, 0]})
    y = [0, 0, 0, 1, 1, 1]
    scaler = StandardScaler().set_output(transform="pandas")
    pipeline = Pipeline([("scale", scaler), ("model", LogisticRegression())]).fit(X, y)
    explanation = shap_values(pipeline, X, X, seed=0)
    total = explanation.values.sum(axis=1) + explanation.base_values
    assert total == pytest.approx(pipeline.decision_function(X))
    assert np.abs(explanation.values[:, 0]).sum() > np.abs(explanation.values[:, 1]).sum()
