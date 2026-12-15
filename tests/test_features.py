"""Tests for step 1.4 (src/features.py): hand-checked values and no peeking at the future."""
import math

import pandas as pd
import pytest

from src.features import build_features, haversine_km


def tx(rows):
    """Build a tiny transactions table. Each row: (trans_num, card, ts, amt, merchant, category)."""
    df = pd.DataFrame(rows, columns=["trans_num", "cc_num", "ts", "amt", "merchant", "category"])
    df["ts"] = pd.to_datetime(df["ts"])
    df["lat"], df["long"] = 40.0, -75.0          # home
    df["merch_lat"], df["merch_long"] = 41.0, -75.0  # 1 degree north = ~111 km
    df["dob"] = "1990-06-15"
    return df


# Card 1 has four transactions; card 2 has one in the middle, which must not affect card 1.
ROWS = [
    ("a", 1, "2020-01-01 10:00", 100.0, "shopA", "grocery_pos"),
    ("b", 1, "2020-01-01 10:30", 50.0, "shopA", "grocery_pos"),
    ("x", 2, "2020-01-01 10:45", 999.0, "shopZ", "travel"),
    ("c", 1, "2020-01-01 11:15", 300.0, "shopB", "shopping_net"),
    ("d", 1, "2020-01-02 23:00", 20.0, "shopA", "grocery_pos"),
]


@pytest.fixture
def feats():
    return build_features(tx(ROWS)).set_index("trans_num")


def test_amt_vs_avg_uses_only_previous_amounts(feats):
    assert math.isnan(feats.loc["a", "amt_vs_avg"])              # no history yet
    assert feats.loc["b", "amt_vs_avg"] == 50 / 100               # avg of [100]
    assert feats.loc["c", "amt_vs_avg"] == 300 / 75               # avg of [100, 50]
    assert feats.loc["d", "amt_vs_avg"] == pytest.approx(20 / 150)  # avg of [100, 50, 300]


def test_velocity_windows_exclude_current_transaction(feats):
    # b at 10:30: one earlier txn (a, 10:00) within the hour.
    assert feats.loc["b", "txn_count_1h"] == 1
    # c at 11:15: window is [10:15, 11:15) -> only b. a (10:00) is too old; card 2's x doesn't count.
    assert feats.loc["c", "txn_count_1h"] == 1
    assert feats.loc["c", "txn_count_24h"] == 2
    assert feats.loc["c", "amt_sum_24h"] == 150
    # d is next day at 23:00: a, b and c are all more than 24h earlier.
    assert feats.loc["d", "txn_count_24h"] == 0
    assert feats.loc["a", "txn_count_1h"] == 0


def test_novelty_flags(feats):
    assert feats.loc[["a", "b", "c", "d"], "new_merchant"].tolist() == [1, 0, 1, 0]
    assert feats.loc[["a", "b", "c", "d"], "new_category"].tolist() == [1, 0, 1, 0]


def test_time_distance_and_age(feats):
    assert feats.loc["d", "hour"] == 23 and feats.loc["d", "is_night"] == 1
    assert feats.loc["a", "is_night"] == 0
    assert feats.loc["a", "distance_km"] == pytest.approx(111.2, abs=0.5)
    assert feats.loc["a", "age"] == 29   # born mid-1990, transaction Jan 2020


def test_adding_a_future_transaction_changes_no_past_features():
    """The leakage test: the past must look identical whatever happens afterwards."""
    before = build_features(tx(ROWS)).set_index("trans_num")
    future = ROWS + [("z", 1, "2020-01-01 10:59", 5000.0, "shopC", "travel")]  # lands between b and c
    after = build_features(tx(future)).set_index("trans_num")
    cols = ["amt_vs_avg", "txn_count_1h", "txn_count_24h", "amt_sum_24h", "new_merchant", "new_category"]
    # a and b happened before z, so they must not change at all.
    pd.testing.assert_frame_equal(before.loc[["a", "b"], cols], after.loc[["a", "b"], cols])
    # c happened after z, so it SHOULD see z (sanity check that the test can fail).
    assert after.loc["c", "txn_count_1h"] == 2


def test_output_is_time_ordered():
    out = build_features(tx(ROWS))
    assert out["trans_num"].tolist() == ["a", "b", "x", "c", "d"]


def test_haversine_known_distance():
    # New York -> London is about 5,570 km.
    assert haversine_km(40.7128, -74.0060, 51.5074, -0.1278) == pytest.approx(5570, rel=0.01)
