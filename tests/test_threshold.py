"""Tests for step 1.8 (src/threshold.py)."""
import numpy as np
import pandas as pd

from src.threshold import alert_stats, days_spanned, threshold_for_capacity


def test_threshold_gives_requested_alerts_per_day():
    scores = np.arange(100) / 100            # 0.00 .. 0.99, over 2 days
    thr = threshold_for_capacity(scores, n_days=2, per_day=5)
    assert (scores >= thr).sum() == 10       # 5 a day x 2 days
    assert thr == 0.90


def test_alert_stats():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    out = alert_stats(y, s, thr=0.5, n_days=1)
    assert out["alerts/day"] == 2 and out["precision"] == 0.5 and out["recall"] == 0.5
    assert out["frauds missed/day"] == 1


def test_days_spanned_is_fractional():
    ts = pd.Series(pd.to_datetime(["2020-01-01 00:00", "2020-01-02 12:00"]))
    assert days_spanned(ts) == 1.5
