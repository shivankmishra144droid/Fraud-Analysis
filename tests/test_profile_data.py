"""Tests for step 1.2 helpers (src/profile_data.py)."""
import pandas as pd

from src.profile_data import md, precision_ceiling


def test_precision_ceiling_is_frauds_over_alerts():
    # 11 real frauds a day, 100 alerts a day -> at most 11 alerts can be right.
    assert precision_ceiling(11, 100) == 0.11


def test_precision_ceiling_caps_at_one():
    # If there are more frauds than alerts, a perfect model is 100% precise.
    assert precision_ceiling(150, 100) == 1.0


def test_markdown_table_formatting():
    df = pd.DataFrame({"name": ["a"], "n": [1234567], "x": [0.5],
                       "day": [pd.Timestamp("2020-06-21")]})
    assert md(df).splitlines() == [
        "| name | n | x | day |",
        "|---|---|---|---|",
        "| a | 1,234,567 | 0.50 | 2020-06-21 |",
    ]
