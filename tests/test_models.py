import numpy as np
import pandas as pd

from src.data import COLUMNS
from src.features import make_features
from src.models import fraud_score, make_baselines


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
