"""Tests for step 1.5 (src/graph_features.py): label delay, smoothing, no future labels."""
import pandas as pd
import pytest

from src.graph_features import merchant_fraud_rate

PRIOR = 0.01
STRENGTH = 10


def tx(rows):
    """rows: (merchant, ts, is_fraud)"""
    df = pd.DataFrame(rows, columns=["merchant", "ts", "is_fraud"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


ROWS = [
    ("shopA", "2020-01-01", 1),   # 0: fraud
    ("shopA", "2020-01-02", 0),   # 1
    ("shopB", "2020-01-03", 1),   # 2: different merchant
    ("shopA", "2020-01-20", 0),   # 3: 19 days after row 0
    ("shopA", "2020-02-15", 0),   # 4: 45 days after row 0, 44 after row 1
]


def rate(rows, delay):
    return merchant_fraud_rate(tx(rows), delay, PRIOR, STRENGTH)


def test_no_history_gives_the_prior():
    r = rate(ROWS, 30)
    assert r[0] == pytest.approx(PRIOR)
    assert r[2] == pytest.approx(PRIOR)   # first known shopB transaction


def test_labels_inside_the_delay_are_not_used():
    # Row 3 is 19 days after the fraud: with a 30-day delay that label isn't confirmed yet.
    assert rate(ROWS, 30)[3] == pytest.approx(PRIOR)
    # With a 7-day delay it is: 1 fraud among 2 known txns (rows 0 and 1), smoothed.
    assert rate(ROWS, 7)[3] == pytest.approx((1 + STRENGTH * PRIOR) / (2 + STRENGTH))


def test_smoothing_after_delay():
    # Row 4: rows 0, 1 (and 3? 26 days earlier -> no) are older than 30 days.
    assert rate(ROWS, 30)[4] == pytest.approx((1 + STRENGTH * PRIOR) / (2 + STRENGTH))


def test_other_merchants_do_not_leak_in():
    # shopB's fraud (row 2) must never affect shopA, even with no delay.
    no_b = [r for r in ROWS if r[0] == "shopA"]
    assert list(rate(ROWS, 0)[[0, 1, 3, 4]]) == pytest.approx(list(rate(no_b, 0)))


def test_future_fraud_does_not_change_past_rates():
    before = rate(ROWS, 30)
    after = rate(ROWS + [("shopA", "2020-03-30", 1)], 30)
    pd.testing.assert_series_equal(before, after.iloc[:len(ROWS)])


def test_current_label_never_used_even_with_zero_delay():
    # Row 0 is a fraud, but its own label can't feed its own feature.
    assert rate(ROWS, 0)[0] == pytest.approx(PRIOR)
