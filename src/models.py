"""Candidate models, imbalance strategies and hyperparameter search."""

import time

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODELS = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "isolation_forest"]
TREE_MODELS = ["random_forest", "xgboost", "lightgbm"]
STRATEGIES = ["none", "class_weight", "undersampling", "smote"]


class AmountRule(ClassifierMixin, BaseEstimator):
    """Baseline without learning: the larger the amount, the more suspicious."""

    def fit(self, X, y):
        self.classes_ = [0, 1]
        return self

    def decision_function(self, X):
        return X["log_amount"].to_numpy()


def make_baselines():
    """Return the two references every model has to beat."""
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "amount_rule": AmountRule(),
    }


def make_classifier(name, settings, weighted=False, fraud_weight=1.0):
    """Create one classifier with its fixed settings.

    Every model runs on a single core, so that training times are comparable.
    fraud_weight is only used by XGBoost, which has no "balanced" option.
    """
    seed = settings["seed"]
    class_weight = "balanced" if weighted else None
    if name == "logistic_regression":
        return LogisticRegression(class_weight=class_weight, max_iter=1000)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=settings["n_trees"]["random_forest"],
            class_weight=class_weight, random_state=seed, n_jobs=1)
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=settings["n_trees"]["boosting"],
            scale_pos_weight=fraud_weight if weighted else 1.0,
            eval_metric="logloss", random_state=seed, n_jobs=1)
    if name == "lightgbm":
        return LGBMClassifier(
            n_estimators=settings["n_trees"]["boosting"], class_weight=class_weight,
            subsample_freq=1, random_state=seed, n_jobs=1, verbose=-1)
    if name == "isolation_forest":
        return IsolationForest(random_state=seed, n_jobs=1)
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(name, strategy, settings, fraud_weight=1.0):
    """Chain scaling, optional resampling and the classifier.

    The imbalanced-learn pipeline runs the resampling step during fit only. When
    the pipeline scores validation or test data, that step is skipped.
    """
    steps = [("scale", StandardScaler().set_output(transform="pandas"))]
    ratio, seed = settings["sampling_ratio"], settings["seed"]
    if strategy == "undersampling":
        steps.append(("resample", RandomUnderSampler(sampling_strategy=ratio, random_state=seed)))
    elif strategy == "smote":
        steps.append(("resample", SMOTE(sampling_strategy=ratio, random_state=seed)))
    classifier = make_classifier(name, settings, strategy == "class_weight", fraud_weight)
    return Pipeline([*steps, ("model", classifier)])


def has_probability(model):
    """Tell whether the scores of a model are probabilities."""
    return hasattr(model, "predict_proba")


def fraud_score(model, X):
    """Return one score per transaction, higher meaning more suspicious."""
    if has_probability(model):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    # Isolation Forest gives low values to anomalies, so the sign is reversed.
    is_isolation_forest = isinstance(getattr(model, "steps", [[None, None]])[-1][1], IsolationForest)
    return -scores if is_isolation_forest else scores


def pr_auc_scorer(model, X, y):
    """Scorer used by the search, valid for models with or without probabilities."""
    return average_precision_score(y, fraud_score(model, X))


def tune(name, strategy, X, y, settings):
    """Search hyperparameters inside the training period.

    Each fold trains on the past and scores the period just after it. Scaling and
    resampling are in the pipeline, so they are fitted again on each fold.
    Returns the best pipeline (not fitted), its cross-validated PR-AUC and its settings.
    """
    fraud_weight = (y == 0).sum() / (y == 1).sum()
    space = {f"model__{key}": values for key, values in settings["search_space"][name].items()}
    search = RandomizedSearchCV(
        make_pipeline(name, strategy, settings, fraud_weight),
        space,
        n_iter=settings["tuning"]["n_candidates"],
        scoring=pr_auc_scorer,
        cv=TimeSeriesSplit(settings["tuning"]["n_folds"]),
        random_state=settings["seed"],
        n_jobs=settings["tuning"]["n_jobs"],
        refit=False,
        error_score="raise",
    )
    search.fit(X, y)
    best = make_pipeline(name, strategy, settings, fraud_weight).set_params(**search.best_params_)
    params = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
    return best, search.best_score_, params


def fit_timed(model, X, y):
    """Fit a model and return it with the training time in seconds."""
    start = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - start


def score_timed(model, X):
    """Score transactions and return the scores with the time in seconds."""
    start = time.perf_counter()
    scores = fraud_score(model, X)
    return scores, time.perf_counter() - start
