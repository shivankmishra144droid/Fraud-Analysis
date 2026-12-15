"""Evaluation metrics for an imbalanced, capacity-limited problem (used from step 1.6 on).

We never report accuracy: with 0.4% fraud, "always legit" is 99.6% accurate.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_precision(y, score, min_precision: float = 0.5) -> float:
    """Highest recall reachable while keeping precision >= min_precision.

    Reads as: "if we insist half our alerts are real fraud, how much fraud do we catch?"
    """
    precision, recall, _ = precision_recall_curve(y, score)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def precision_top_k_per_day(y, score, ts, k: int = 100) -> float:
    """Average over days of: precision of the k highest-scored transactions that day.

    This is the analyst view: "the team reviews 100 alerts a day; how many are fraud?"
    """
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score), "day": pd.to_datetime(ts).dt.date})
    top = df.sort_values("s", ascending=False).groupby("day").head(k)
    return float(top.groupby("day")["y"].mean().mean())


def all_metrics(y, score, ts, k: int = 100) -> dict:
    return {
        "PR-AUC": average_precision_score(y, score),
        "ROC-AUC": roc_auc_score(y, score),
        "recall@P0.5": recall_at_precision(y, score, 0.5),
        f"precision top-{k}/day": precision_top_k_per_day(y, score, ts, k),
    }
