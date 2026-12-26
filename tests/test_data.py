import pandas as pd
import pytest

from src.data import COLUMNS, check_raw, drop_duplicates, load_raw, split_by_time


def small_frame(times, classes):
    """Hand-written data: every V column is 0, only Time, Amount and Class matter."""
    df = pd.DataFrame(0.0, index=range(len(times)), columns=COLUMNS)
    df["Time"] = times
    df["Amount"] = 10.0
    df["Class"] = classes
    return df


def test_splits_do_not_overlap_in_time():
    df = small_frame([9, 1, 8, 2, 7, 3, 6, 4, 5, 10], [0] * 10)
    parts = split_by_time(df, 0.6, 0.2)
    assert parts["train"]["Time"].tolist() == [1, 2, 3, 4, 5, 6]
    assert parts["validation"]["Time"].tolist() == [7, 8]
    assert parts["test"]["Time"].tolist() == [9, 10]


def test_transactions_of_the_same_second_stay_together():
    # A cut after 6 rows would separate the three transactions of second 5.
    df = small_frame([1, 2, 3, 4, 5, 5, 5, 8, 9, 10], [0] * 10)
    parts = split_by_time(df, 0.6, 0.2)
    assert parts["train"]["Time"].max() < parts["validation"]["Time"].min()
    assert parts["validation"]["Time"].max() < parts["test"]["Time"].min()
    assert sum(len(part) for part in parts.values()) == 10


def test_drop_duplicates_reports_removed_rows_and_frauds():
    df = small_frame([1, 1, 2, 3, 3], [0, 0, 0, 1, 1])
    clean, summary = drop_duplicates(df)
    assert clean["Time"].tolist() == [1, 2, 3]
    assert summary["rows_removed"] == 2
    assert summary["frauds_removed"] == 1


def test_check_raw_rejects_a_wrong_file():
    df = small_frame([1, 2], [0, 1])
    check_raw(df, expected_rows=2, expected_frauds=1)
    with pytest.raises(ValueError, match="rows"):
        check_raw(df, expected_rows=3, expected_frauds=1)
    with pytest.raises(ValueError, match="frauds"):
        check_raw(df, expected_rows=2, expected_frauds=2)
    df.loc[0, "V1"] = None
    with pytest.raises(ValueError, match="missing"):
        check_raw(df, expected_rows=2, expected_frauds=1)


def test_missing_file_explains_how_to_download_it():
    settings = {"data": {"path": "data/raw/does_not_exist.csv"}}
    with pytest.raises(SystemExit, match="kaggle.com"):
        load_raw(settings)
