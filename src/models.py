"""Candidate models: baselines first."""

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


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


def has_probability(model):
    """Tell whether the scores of a model are probabilities."""
    return hasattr(model, "predict_proba")


def fraud_score(model, X):
    """Return one score per transaction, higher meaning more suspicious."""
    if has_probability(model):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
