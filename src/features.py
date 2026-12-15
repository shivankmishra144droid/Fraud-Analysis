"""Step 1.4: point-in-time customer features.

Run:  .venv\\Scripts\\python.exe -m src.features      (writes data/processed/features.parquet)

THE RULE: every feature for a transaction uses only that card's transactions from
*strictly before* it. At scoring time the bank knows the past, not the future, and not
the current transaction's outcome. Breaking this rule is "feature leakage": great offline
scores that collapse in production.

Two pandas tools enforce it:
  * cumulative counts/sums minus the current row  -> "everything before me"
  * time-based rolling windows with closed="left" -> "the last 1h/24h, excluding me"
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.split import assign_split

IN_PATH = Path("data/processed/transactions.parquet")
OUT_PATH = Path("data/processed/features.parquet")

FEATURES = ["amt", "amt_vs_avg", "txn_count_1h", "txn_count_24h", "amt_sum_24h",
            "distance_km", "hour", "is_night", "new_merchant", "new_category",
            "age", "category"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points on Earth (works on whole columns).

    Straight-line distance on a flat map is wrong for lat/long; haversine measures
    along the Earth's surface (radius ~6371 km).
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def rolling_past(df: pd.DataFrame, window: str, how: str) -> pd.Series:
    """Count or sum of a card's amounts in the `window` before each transaction.

    closed="left" makes the window [t - window, t): the current transaction (and any other
    at the exact same second) is excluded, so the feature never sees "now" or the future.
    `df` must be sorted by cc_num, then ts.
    """
    roll = df.set_index("ts").groupby("cc_num", sort=False)["amt"].rolling(window, closed="left")
    out = roll.count() if how == "count" else roll.sum()
    # An empty window gives NaN; "no transactions in the last hour" really means 0.
    return pd.Series(out.to_numpy(), index=df.index).fillna(0)


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Add the point-in-time features to a transactions table (any row order in, time order out)."""
    # Sort each card's history in time order; trans_num breaks ties so results are repeatable.
    df = tx.sort_values(["cc_num", "ts", "trans_num"], kind="mergesort").reset_index(drop=True)
    card = df.groupby("cc_num", sort=False)

    # How many of this card's transactions came before this one (0 for the first).
    n_before = card.cumcount()

    # Average of PREVIOUS amounts: (running total - this amount) / number before.
    # A card's first transaction has no history -> NaN (LightGBM handles missing values;
    # D08). We don't fill with 1.0 because "unknown" and "typical" are different things.
    prev_mean = (card["amt"].cumsum() - df["amt"]) / n_before.replace(0, np.nan)
    df["amt_vs_avg"] = df["amt"] / prev_mean

    # Velocity: stolen cards are used in quick bursts (step 1.2: ~10 frauds in ~2 days).
    df["txn_count_1h"] = rolling_past(df, "1h", "count")
    df["txn_count_24h"] = rolling_past(df, "24h", "count")
    df["amt_sum_24h"] = rolling_past(df, "24h", "sum")

    # Where and when.
    df["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    df["hour"] = df["ts"].dt.hour
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] < 4)).astype("int8")

    # Novelty: first time this card has used this merchant / this category.
    df["new_merchant"] = (df.groupby(["cc_num", "merchant"], sort=False).cumcount() == 0).astype("int8")
    df["new_category"] = (df.groupby(["cc_num", "category"], sort=False).cumcount() == 0).astype("int8")

    # Age in whole years at the time of the transaction (not "today").
    df["age"] = ((df["ts"] - pd.to_datetime(df["dob"])).dt.days // 365.25).astype("int16")

    # LightGBM can split on a categorical directly (D09), so keep one column, not 14 one-hots.
    df["category"] = df["category"].astype("category")

    return df.sort_values(["ts", "trans_num"], kind="mergesort").reset_index(drop=True)


def main() -> None:
    tx = duckdb.sql(f"SELECT * FROM '{IN_PATH.as_posix()}'").df()
    df = build_features(tx)
    df["split"] = assign_split(df["ts"], df["source"])

    keep = ["trans_num", "ts", "cc_num", "merchant", "split", "is_fraud"] + [f for f in FEATURES if f != "amt"] + ["amt"]
    df[keep].to_parquet(OUT_PATH, index=False)

    print(f"Wrote {len(df):,} rows x {len(keep)} columns to {OUT_PATH}")
    # Quick look: mean of each numeric feature for fraud vs legit, TRAIN rows only.
    train = df[df["split"] == "train"]
    num = [f for f in FEATURES if f != "category"]
    print(train.groupby("is_fraud")[num].mean().T.round(2).to_string())
    print("first-transaction rows (amt_vs_avg is NaN):", int(df["amt_vs_avg"].isna().sum()))


if __name__ == "__main__":
    main()
