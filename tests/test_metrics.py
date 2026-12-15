"""Tests for src/metrics.py on tiny hand-checkable examples."""
import pandas as pd
import pytest

from src.metrics import precision_top_k_per_day, recall_at_precision


def test_recall_at_precision():
    # Scores ranked: 0.9 (fraud), 0.8 (fraud), 0.7 (legit), 0.6 (fraud), 0.1 (legit)
    y = [1, 1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.1]
    # Flag top 2: P=1.0, R=2/3. Top 4: P=3/4, R=1.0. So at P>=0.5 we can reach recall 1.0.
    assert recall_at_precision(y, s, 0.5) == pytest.approx(1.0)
    # At P>=0.9 we must stop after 2: recall 2/3.
    assert recall_at_precision(y, s, 0.9) == pytest.approx(2 / 3)


def test_precision_top_k_per_day_averages_days():
    ts = pd.Series(pd.to_datetime(["2020-01-01 10:00"] * 3 + ["2020-01-02 10:00"] * 3))
    y = [1, 0, 0, 0, 0, 1]
    s = [0.9, 0.8, 0.1, 0.9, 0.8, 0.1]
    # Day 1 top-2 = [fraud, legit] -> 0.5; day 2 top-2 = [legit, legit] -> 0.0; mean 0.25.
    assert precision_top_k_per_day(y, s, ts, k=2) == pytest.approx(0.25)
