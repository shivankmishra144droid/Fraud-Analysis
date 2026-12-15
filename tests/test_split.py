"""Tests for step 1.3 (src/split.py)."""
import pandas as pd

from src.split import assign_split


def split_of(ts, source):
    return assign_split(pd.Series(pd.to_datetime(ts)), pd.Series(source)).tolist()


def test_boundary_at_midnight_april_1():
    # Last second of March is train; the first second of April is validation.
    assert split_of(["2020-03-31 23:59:59", "2020-04-01 00:00:00"], ["train", "train"]) == ["train", "valid"]


def test_test_file_is_always_test():
    # The test file is test by definition, whatever its date.
    assert split_of(["2020-06-21 12:14:25", "2020-12-31 23:59:34"], ["test", "test"]) == ["test", "test"]


def test_early_rows_are_train():
    assert split_of(["2019-01-01 00:00:18"], ["train"]) == ["train"]


def test_keeps_row_order_and_index():
    ts = pd.Series(pd.to_datetime(["2020-05-01", "2019-05-01"]), index=[10, 11])
    out = assign_split(ts, pd.Series(["train", "train"], index=[10, 11]))
    assert out.to_dict() == {10: "valid", 11: "train"}
