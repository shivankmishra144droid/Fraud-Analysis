"""Steps 1.6-1.7: train the fraud models and compare them.

Run:  .venv\\Scripts\\python.exe -m src.train      (writes reports/metrics.md, saves models)

Rules (vault/Milestones/02, 03):
  * fit on TRAIN only; anything fitted (scaler, imputer, encoder) learns from train only
  * use VALIDATION for choices (early stopping); report TEST once
  * never accuracy: PR-AUC, ROC-AUC, recall at precision 0.5, precision of top-100/day
"""
from pathlib import Path

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.metrics import all_metrics

FEATURES_PATH = Path("data/processed/features.parquet")
MODEL_DIR = Path("data/processed")
REPORT = Path("reports/metrics.md")
SEED = 42

NUMERIC = ["amt", "amt_vs_avg", "txn_count_1h", "txn_count_24h", "amt_sum_24h",
           "distance_km", "hour", "is_night", "new_merchant", "new_category", "age",
           "merchant_fraud_rate"]
CATEGORICAL = ["category"]
FEATURES = NUMERIC + CATEGORICAL
# Money-like features are very skewed ($1 to $29k). A linear model works much better on log scale.
SKEWED = ["amt", "amt_vs_avg", "amt_sum_24h"]


def load() -> dict:
    df = pd.read_parquet(FEATURES_PATH)
    return {name: df[df["split"] == name].reset_index(drop=True) for name in ["train", "valid", "test"]}


def train_logreg(train: pd.DataFrame):
    """Baseline: logistic regression. Its job is to prove the complex model earns its place.

    Pipeline = every preprocessing step is fitted on train only and replayed on valid/test.
    """
    other = [c for c in NUMERIC if c not in SKEWED]
    prep = ColumnTransformer([
        # log1p for skewed money, median-fill the first-transaction NaN (with a "was missing" flag), scale.
        ("skewed", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 FunctionTransformer(np.log1p), StandardScaler()), SKEWED),
        ("other", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    # class_weight="balanced": each fraud counts ~170x a legit row, so the rare class isn't ignored.
    model = make_pipeline(prep, LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit(train[FEATURES], train["is_fraud"])
    return model


def train_lgbm(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> lgb.LGBMClassifier:
    """Main model: gradient-boosted trees (LightGBM).

    Trees handle what the baseline needed help with: skewed amounts (no log needed),
    missing values (the NaN for a card's first transaction), interactions
    ("large amount AND at night") and categories (native categorical splits).
    """
    pos = train["is_fraud"].sum()
    model = lgb.LGBMClassifier(
        n_estimators=3000,           # upper bound; early stopping picks the real number
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,        # each leaf needs 50 rows, so trees don't memorise single frauds
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        scale_pos_weight=(len(train) - pos) / pos,   # ~170: weight frauds like the LR baseline
        random_state=SEED, verbose=-1,
    )
    # Early stopping: stop adding trees when VALIDATION PR-AUC hasn't improved for 100 rounds.
    model.fit(train[features], train["is_fraud"],
              # eval_set is deprecated in LightGBM 4.7, but its replacement (eval_X) rejects DataFrames,
              # which we need for the native categorical column. Kept on purpose; pinned version.
              eval_set=[(valid[features], valid["is_fraud"])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def evaluate(name: str, scores: dict, splits: dict) -> list[dict]:
    rows = []
    for split in ["valid", "test"]:
        m = all_metrics(splits[split]["is_fraud"], scores[split], splits[split]["ts"])
        rows.append({"model": name, "split": split, **{k: round(v, 4) for k, v in m.items()}})
    return rows


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main() -> None:
    s = load()
    results = []

    lr = train_logreg(s["train"])
    joblib.dump(lr, MODEL_DIR / "logreg.joblib")
    results += evaluate("LogReg (baseline)", {k: lr.predict_proba(s[k][FEATURES])[:, 1] for k in ["valid", "test"]}, s)

    lgbm = train_lgbm(s["train"], s["valid"], FEATURES)
    results += evaluate("LightGBM", {k: lgbm.predict_proba(s[k][FEATURES])[:, 1] for k in ["valid", "test"]}, s)

    # Ablation: same model without the merchant graph feature. Does it earn its place?
    no_graph = [f for f in FEATURES if f != "merchant_fraud_rate"]
    ablation = train_lgbm(s["train"], s["valid"], no_graph)
    results += evaluate("LightGBM - no merchant rate", {k: ablation.predict_proba(s[k][no_graph])[:, 1] for k in ["valid", "test"]}, s)

    # Pick the final model on VALIDATION PR-AUC only (never on test). On a tie or near-tie
    # the simpler model wins: fewer features = less to compute, explain and monitor.
    val = {r["model"]: r["PR-AUC"] for r in results if r["split"] == "valid"}
    if val["LightGBM - no merchant rate"] >= val["LightGBM"] - 0.001:
        final, final_features, final_name = ablation, no_graph, "LightGBM - no merchant rate"
    else:
        final, final_features, final_name = lgbm, FEATURES, "LightGBM"
    final.booster_.save_model(str(MODEL_DIR / "lgbm.txt"))
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(
        {"model": final_name, "features": final_features, "trees": final.best_iteration_}, indent=2))
    print(f"Final model: {final_name} ({final.best_iteration_} trees), chosen on validation PR-AUC")

    # Which features does the model lean on? (gain = total loss reduction from splits on it)
    gain = pd.Series(final.booster_.feature_importance("gain"), index=final_features)
    importance = (100 * gain / gain.sum()).round(1).sort_values(ascending=False)

    table = pd.DataFrame(results)
    REPORT.write_text("# Model metrics (steps 1.6-1.7)\n\nGenerated by `src/train.py`. "
                      "Test = 2020-06-21 to 2020-12-31, never used for any choice.\n\n"
                      + to_markdown(table)
                      + f"\n\n**Final model: {final_name}**, {final.best_iteration_} trees (early stopping on validation PR-AUC). "
                      + "Chosen by validation PR-AUC; on a near-tie the simpler model wins.\n\n"
                      + "## Final model feature importance (% of total gain)\n\n"
                      + to_markdown(importance.rename("gain %").reset_index().rename(columns={"index": "feature"}))
                      + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(importance.to_string())


if __name__ == "__main__":
    main()
