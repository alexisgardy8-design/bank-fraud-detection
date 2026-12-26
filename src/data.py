"""Load the Kaggle file, check it, remove duplicates and split it by time."""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]

DOWNLOAD_HELP = """
Dataset not found: {path}

1. Sign in to Kaggle and open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click "Download" and unzip the archive.
3. Move creditcard.csv to {path}
"""


def load_settings():
    """Read every parameter of the project from config/settings.yaml."""
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_raw(settings):
    """Read the CSV and stop if it is missing or is not the expected file."""
    path = ROOT / settings["data"]["path"]
    if not path.exists():
        raise SystemExit(DOWNLOAD_HELP.format(path=path))
    df = pd.read_csv(path)
    check_raw(df, settings["data"]["expected_rows"], settings["data"]["expected_frauds"])
    return df


def check_raw(df, expected_rows, expected_frauds):
    """Raise an error if the columns, the counts or the values are not as published."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")
    if df["Class"].sum() != expected_frauds:
        raise ValueError(f"Expected {expected_frauds} frauds, found {df['Class'].sum()}")
    if df.isna().any().any():
        raise ValueError("The file contains missing values")


def drop_duplicates(df):
    """Remove exact duplicates and return the clean data with a summary of the effect."""
    clean = df.drop_duplicates().reset_index(drop=True)
    summary = {
        "rows_before": len(df),
        "rows_after": len(clean),
        "rows_removed": len(df) - len(clean),
        "frauds_before": int(df["Class"].sum()),
        "frauds_after": int(clean["Class"].sum()),
        "frauds_removed": int(df["Class"].sum() - clean["Class"].sum()),
    }
    return clean, summary


def split_by_time(df, train_share, validation_share):
    """Split into past (train), more recent (validation) and most recent (test).

    The cuts are made on Time values, not on row numbers, so transactions that
    share the same second always end up in the same part.
    """
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    validation_start = df["Time"].iloc[int(len(df) * train_share)]
    test_start = df["Time"].iloc[int(len(df) * (train_share + validation_share))]
    return {
        "train": df[df["Time"] < validation_start],
        "validation": df[(df["Time"] >= validation_start) & (df["Time"] < test_start)],
        "test": df[df["Time"] >= test_start],
    }


def describe_splits(splits):
    """Summarise the size, the fraud count and the period of each part."""
    rows = []
    for name, part in splits.items():
        rows.append({
            "split": name,
            "rows": len(part),
            "frauds": int(part["Class"].sum()),
            "fraud_rate": part["Class"].mean(),
            "fraud_amount": part.loc[part["Class"] == 1, "Amount"].sum(),
            "first_hour": part["Time"].min() / 3600,
            "last_hour": part["Time"].max() / 3600,
        })
    return pd.DataFrame(rows)
