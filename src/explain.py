"""Step 1.9: SHAP reason codes for every test alert, saved to the SQLite alerts table.

Run:  .venv\\Scripts\\python.exe -m src.explain     (writes data/app.sqlite: table `alerts`)

SHAP splits ONE prediction into per-feature contributions that add up exactly:
    bias + contribution(amt) + contribution(hour) + ... = the model's raw score (log-odds)
A positive contribution pushed this transaction toward "fraud". We keep the top 3
positive ones and turn them into plain English for the analyst (and later, the agent).

We use LightGBM's built-in TreeSHAP (`pred_contrib=True`): the same algorithm as
shap.TreeExplainer, exact for tree models, and fast enough for ~20k alerts.

Why SQLite (Master Plan F6): the alerts table will be written by the API and updated by
the analyst app at the same time; DuckDB allows only one writing process, SQLite handles this.
"""
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.threshold import load_model

DATA = Path("data/processed")
DB_PATH = Path("data/app.sqlite")
TOP_N = 3


def reason_text(feature: str, row: pd.Series) -> str:
    """One plain-English sentence for why `feature` raised this transaction's score."""
    v = row[feature]
    # Templates are lambdas so only the chosen one is formatted (a category is text, not a number).
    texts = {
        "amt_vs_avg": lambda: "first transaction on this card" if pd.isna(v) else f"amount {v:.1f}x this card's usual",
        "amt": lambda: f"amount ${v:,.2f}",
        "amt_sum_24h": lambda: f"${v:,.0f} already spent on this card in the previous 24h",
        "txn_count_24h": lambda: f"{int(v)} transactions on this card in the previous 24h",
        "txn_count_1h": lambda: f"{int(v)} transactions on this card in the previous hour",
        "hour": lambda: f"transaction at {row['ts']:%H:%M}",
        "is_night": lambda: f"night-time transaction ({row['ts']:%H:%M})",
        "category": lambda: f"merchant category '{v}'",
        "age": lambda: f"cardholder age {int(v)}",
        "distance_km": lambda: f"merchant {v:,.0f} km from home",
        "new_merchant": lambda: "first purchase at this merchant" if v else "repeat merchant",
        "new_category": lambda: "first purchase in this category" if v else "familiar category",
        "merchant_fraud_rate": lambda: f"merchant past fraud rate {v:.1%}",
    }
    return texts[feature]()


def top_reasons(contrib: np.ndarray, features: list[str], row: pd.Series, n: int = TOP_N) -> list[str]:
    """Top-n features that pushed toward fraud (positive contributions only), as text."""
    order = np.argsort(contrib)[::-1]
    return [reason_text(features[i], row) for i in order[:n] if contrib[i] > 0]


def main() -> None:
    booster, features = load_model()
    threshold = json.loads((DATA / "threshold.json").read_text())["threshold"]
    df = pd.read_parquet(DATA / "features.parquet")
    test = df[df["split"] == "test"].reset_index(drop=True)

    test["score"] = booster.predict(test[features])
    alerts = test[test["score"] >= threshold].reset_index(drop=True)

    # One row per alert: one contribution per feature, plus a final bias column.
    contrib = booster.predict(alerts[features], pred_contrib=True)
    # Sanity check, SHAP's defining property: contributions + bias = raw score (log-odds).
    raw = booster.predict(alerts[features], raw_score=True)
    assert np.allclose(contrib.sum(axis=1), raw), "SHAP contributions don't add up"

    reasons = [top_reasons(contrib[i, :-1], features, alerts.iloc[i]) for i in range(len(alerts))]
    for k in range(TOP_N):
        alerts[f"reason_{k + 1}"] = [r[k] if len(r) > k else None for r in reasons]

    raw_tx = pd.read_parquet(DATA / "transactions.parquet",
                             columns=["trans_num", "category", "city", "state"])
    out = alerts.drop(columns=["category"]).merge(raw_tx, on="trans_num", how="left")
    out = out[["trans_num", "ts", "cc_num", "merchant", "category", "amt", "city", "state", "score",
               "reason_1", "reason_2", "reason_3", "is_fraud"]]
    out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["status"] = "new"    # the analyst app will set escalated / closed (Milestone 06)

    with sqlite3.connect(DB_PATH) as con:
        con.execute("DROP TABLE IF EXISTS alerts")
        con.execute("""CREATE TABLE alerts (
            trans_num TEXT PRIMARY KEY, ts TEXT, cc_num INTEGER, merchant TEXT, category TEXT,
            amt REAL, city TEXT, state TEXT, score REAL,
            reason_1 TEXT, reason_2 TEXT, reason_3 TEXT, is_fraud INTEGER, status TEXT)""")
        out.to_sql("alerts", con, if_exists="append", index=False)

    n_days = (test["ts"].max() - test["ts"].min()).total_seconds() / 86400
    print(f"{len(out):,} alerts ({len(out) / n_days:.1f}/day) written to {DB_PATH}")
    print("Most common first reasons:")
    first = out["reason_1"].str.replace(r"[\d$.,:x]+", "#", regex=True)  # group by reason type
    print(first.value_counts().head(6).to_string())
    print("\nExamples (2 fraud, 1 false alarm):")
    ex = pd.concat([out[out.is_fraud == 1].head(2), out[out.is_fraud == 0].head(1)])
    for r in ex.itertuples():
        print(f"  [{'FRAUD' if r.is_fraud else 'legit'}] {r.ts} ${r.amt:,.2f} {r.category} score={r.score:.3f}")
        for reason in (r.reason_1, r.reason_2, r.reason_3):
            if isinstance(reason, str):
                print(f"      - {reason}")


if __name__ == "__main__":
    main()
