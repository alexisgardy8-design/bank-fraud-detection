"""Turn raw transactions into model inputs."""

import numpy as np


def make_features(df):
    """Keep V1 to V28 and replace Amount by log(1 + Amount).

    Each row is transformed on its own, nothing is learned from the data, so this
    step cannot leak information. Scaling, which does learn from the data, lives
    in the model pipeline. Time is left out: two days cannot show a daily pattern.
    """
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    return X
