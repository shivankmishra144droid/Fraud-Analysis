"""Tests for step 1.9 (src/explain.py): reason text and top-3 selection, plus SHAP additivity."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.explain import reason_text, top_reasons

ROW = pd.Series({"ts": pd.Timestamp("2020-07-01 23:14"), "amt": 912.5, "amt_vs_avg": 8.24,
                 "category": "shopping_net", "txn_count_1h": 3, "is_night": 1, "age": 41})


def test_reason_text_is_plain_english():
    assert reason_text("amt", ROW) == "amount $912.50"
    assert reason_text("amt_vs_avg", ROW) == "amount 8.2x this card's usual"
    assert reason_text("is_night", ROW) == "night-time transaction (23:14)"
    assert reason_text("category", ROW) == "merchant category 'shopping_net'"


def test_first_transaction_has_its_own_reason():
    assert reason_text("amt_vs_avg", ROW.copy().replace({8.24: np.nan})) == "first transaction on this card"


def test_top_reasons_keeps_only_positive_contributions_in_order():
    features = ["amt", "category", "is_night", "age"]
    contrib = np.array([0.5, -2.0, 1.5, 0.1])        # category pushed toward legit: never a "reason"
    assert top_reasons(contrib, features, ROW) == [
        "night-time transaction (23:14)", "amount $912.50", "cardholder age 41"]
    assert top_reasons(np.array([-1.0, -1.0, 0.2, -1.0]), features, ROW) == ["night-time transaction (23:14)"]


def test_shap_contributions_add_up_to_the_raw_score():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = (X["a"] + 0.5 * X["b"] > 1).astype(int)
    booster = lgb.train({"objective": "binary", "verbose": -1, "seed": 0}, lgb.Dataset(X, y), 20)
    contrib = booster.predict(X, pred_contrib=True)
    assert np.allclose(contrib.sum(axis=1), booster.predict(X, raw_score=True))
