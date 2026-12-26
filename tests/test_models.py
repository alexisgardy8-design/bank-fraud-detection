import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from src.data import COLUMNS
from src.features import make_features
from src.models import MODELS, fraud_score, make_baselines, make_pipeline, tune


def small_transactions(n, fraud_rows):
    """Deterministic hand-made rows: frauds have a high V1, others a low one."""
    df = pd.DataFrame(0.0, index=range(n), columns=COLUMNS)
    df["Time"] = range(n)
    df["Amount"] = [float(i % 7) for i in range(n)]
    df["V1"] = [(i % 5) / 10 for i in range(n)]
    df["V2"] = [(i % 3) / 10 for i in range(n)]
    df["Class"] = 0
    df.loc[fraud_rows, "Class"] = 1
    df.loc[fraud_rows, "V1"] += 5.0
    return df


def test_features_leave_out_time_and_class():
    X = make_features(small_transactions(10, [3]))
    assert "Time" not in X and "Class" not in X
    assert X["log_amount"].iloc[6] == np.log(7)


def test_baselines_scores():
    df = small_transactions(10, [3])
    X = make_features(df)
    models = {name: model.fit(X, df["Class"]) for name, model in make_baselines().items()}
    assert np.allclose(fraud_score(models["dummy"], X), 0.1)
    assert fraud_score(models["amount_rule"], X).argmax() == 6


SETTINGS = {
    "seed": 0,
    "sampling_ratio": 0.5,
    "n_trees": {"random_forest": 5, "boosting": 5},
    "tuning": {"n_candidates": 2, "n_folds": 2, "n_jobs": 1},
    "search_space": {"logistic_regression": {"C": [0.1, 1.0]}},
}


@pytest.mark.parametrize("strategy, expected_rows", [("undersampling", 24), ("smote", 48)])
def test_resampling_only_changes_the_training_data(strategy, expected_rows, monkeypatch):
    # 8 frauds and 32 legitimate rows. With a ratio of 1/2, undersampling keeps
    # 16 legitimate rows (24 in total) and SMOTE creates 8 frauds (48 in total).
    df = small_transactions(40, list(range(0, 40, 5)))
    X, y = make_features(df), df["Class"]
    pipeline = make_pipeline("logistic_regression", strategy, SETTINGS)

    seen_by_classifier = []
    original_fit = LogisticRegression.fit

    def spy_fit(self, X, y, *args, **kwargs):
        seen_by_classifier.append(len(X))
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", spy_fit)
    pipeline.fit(X, y)
    assert seen_by_classifier == [expected_rows]

    # Scoring new data must return one score per row and never call the sampler.
    def forbidden(*args, **kwargs):
        raise AssertionError("resampling was applied outside training")

    monkeypatch.setattr(type(pipeline.named_steps["resample"]), "fit_resample", forbidden)
    assert len(fraud_score(pipeline, X.iloc[:7])) == 7


def test_scaler_only_learns_from_training_data():
    df = small_transactions(40, list(range(0, 40, 5)))
    X, y = make_features(df), df["Class"]
    pipeline = make_pipeline("logistic_regression", "none", SETTINGS).fit(X[:30], y[:30])
    before = pipeline.named_steps["scale"].mean_.copy()
    fraud_score(pipeline, X[30:] + 1000)
    assert np.allclose(before, X[:30].mean())
    assert np.allclose(before, pipeline.named_steps["scale"].mean_)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_ranks_an_obvious_fraud_first(name):
    df = small_transactions(400, list(range(0, 400, 20)))
    X, y = make_features(df), df["Class"]
    scores = fraud_score(make_pipeline(name, "none", SETTINGS).fit(X, y), X)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_tuning_folds_always_train_on_the_past():
    df = small_transactions(60, list(range(0, 60, 5)))
    X, y = make_features(df), df["Class"]
    folds = list(TimeSeriesSplit(SETTINGS["tuning"]["n_folds"]).split(X))
    assert all(train.max() < valid.min() for train, valid in folds)
    _, score, params = tune("logistic_regression", "none", X, y, SETTINGS)
    assert score == 1.0 and params["C"] in (0.1, 1.0)
