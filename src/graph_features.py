"""Step 1.5: merchant fraud rate (a one-hop graph feature) with a label delay, plus graph stats.

Run:  .venv\\Scripts\\python.exe -m src.graph_features
      (adds `merchant_fraud_rate` to data/processed/features.parquet, writes reports/graph_features.md)

Cards and merchants form a bipartite graph: a card is linked to every merchant it paid.
"How much confirmed fraud has flowed through this merchant?" is information from the
merchant's neighbours in that graph. In a bank it can flag a compromised merchant
(e.g. a skimmer at one shop).

LABEL DELAY (the key idea): a bank does NOT know a transaction was fraud right away.
The customer has to notice, call, and the chargeback has to be confirmed, which takes weeks.
So at time t we may only count labels of transactions older than t - delay. Using
labels from 5 minutes ago would be leakage: the feature would know things the bank
couldn't know yet.
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES_PATH = Path("data/processed/features.parquet")
REPORT = Path("reports/graph_features.md")

LABEL_DELAY_DAYS = 30
PRIOR_STRENGTH = 100   # the prior counts as if we'd already seen 100 transactions at the global rate


def merchant_fraud_rate(df: pd.DataFrame, delay_days: float, prior: float,
                        strength: float = PRIOR_STRENGTH) -> pd.Series:
    """Smoothed share of known-fraud among a merchant's transactions older than `delay_days`.

    For a transaction at time t, "known" = same merchant, timestamp strictly before
    t - delay. Smoothing: (known_frauds + strength * prior) / (known_txns + strength).
    A merchant with no known history gets exactly `prior`, and one fraud among 3
    transactions doesn't become a 33% "fraud merchant".
    """
    out = np.empty(len(df))
    delay = np.timedelta64(int(delay_days * 86400), "s")
    for _, idx in df.groupby("merchant", sort=False).indices.items():
        g = df.iloc[idx].sort_values("ts", kind="mergesort")   # this merchant's history, in time order
        ts = g["ts"].to_numpy()
        cum_fraud = np.concatenate([[0], np.cumsum(g["is_fraud"].to_numpy())])
        # How many of this merchant's transactions happened strictly before t - delay?
        n_known = np.searchsorted(ts, ts - delay, side="left")
        frauds_known = cum_fraud[n_known]
        rate = (frauds_known + strength * prior) / (n_known + strength)
        out[df.index.get_indexer(g.index)] = rate
    return pd.Series(out, index=df.index)


def graph_stats(train: pd.DataFrame) -> dict:
    """Build the card-merchant bipartite graph from TRAIN rows and summarise its shape."""
    edges = train.groupby(["cc_num", "merchant"]).size().reset_index(name="n_txns")
    G = nx.Graph()
    G.add_nodes_from(("card", c) for c in edges["cc_num"].unique())
    G.add_nodes_from(("merchant", m) for m in edges["merchant"].unique())
    G.add_weighted_edges_from(
        (("card", c), ("merchant", m), w) for c, m, w in edges.itertuples(index=False))
    cards = [n for n in G if n[0] == "card"]
    merchants = [n for n in G if n[0] == "merchant"]
    return {
        "cards": len(cards),
        "merchants": len(merchants),
        "edges (card-merchant pairs)": G.number_of_edges(),
        "density (share of possible pairs)": round(nx.bipartite.density(G, cards), 3),
        "median merchants per card": int(np.median([G.degree(n) for n in cards])),
        "median cards per merchant": int(np.median([G.degree(n) for n in merchants])),
        "connected components": nx.number_connected_components(G),
    }


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train = df[df["split"] == "train"]
    # Prior = fraud rate of the training period: one constant, from training labels only.
    prior = float(train["is_fraud"].mean())

    # How much does the delay matter? Score the feature ALONE on validation.
    valid_mask = (df["split"] == "valid").to_numpy()
    rows = []
    for delay in [0, 7, 30, 60]:
        rate = merchant_fraud_rate(df, delay, prior)
        y, s = df.loc[valid_mask, "is_fraud"], rate[valid_mask]
        rows.append({"delay_days": delay, "valid_roc_auc": round(roc_auc_score(y, s), 3),
                     "valid_pr_auc": round(average_precision_score(y, s), 4)})
        if delay == LABEL_DELAY_DAYS:
            df["merchant_fraud_rate"] = rate
    sensitivity = pd.DataFrame(rows)

    # Does the merchant rate know anything the CATEGORY doesn't? Rank fraud vs legit
    # *within* each category: ~0.5 means "no extra information beyond category".
    valid = df[valid_mask]
    within = [roc_auc_score(g["is_fraud"], g["merchant_fraud_rate"])
              for _, g in valid.groupby("category", observed=True) if g["is_fraud"].nunique() == 2]
    within_auc = float(np.mean(within))

    stats = graph_stats(train)
    df.to_parquet(FEATURES_PATH, index=False)

    base_pr = df.loc[valid_mask, "is_fraud"].mean()
    REPORT.write_text(
        "# Merchant graph feature (step 1.5)\n\nGenerated by `src/graph_features.py`.\n\n"
        f"Prior (train fraud rate) = {prior:.4%}, prior strength = {PRIOR_STRENGTH} transactions, "
        f"chosen delay = {LABEL_DELAY_DAYS} days.\n\n"
        "## Label-delay sensitivity (feature alone, validation set)\n\n"
        f"A random score has ROC-AUC 0.5 and PR-AUC = the fraud rate ({base_pr:.4f}).\n\n"
        "| delay (days) | ROC-AUC | PR-AUC |\n|---|---|---|\n"
        + "\n".join(f"| {r.delay_days} | {r.valid_roc_auc} | {r.valid_pr_auc} |" for r in sensitivity.itertuples())
        + "\n\nDelay 0 is the unrealistic one: it assumes fraud is confirmed instantly.\n\n"
        f"**Within-category ROC-AUC = {within_auc:.3f}** (average over categories). About 0.5 means the merchant "
        "rate adds no information beyond the merchant's category on this simulated data: the simulator "
        "doesn't concentrate fraud at particular merchants. The 1.7 ablation checks this inside the model.\n\n"
        "## Card-merchant graph (train period)\n\n| stat | value |\n|---|---|\n"
        + "\n".join(f"| {k} | {v:,} |" for k, v in stats.items()) + "\n",
        encoding="utf-8")
    print(sensitivity.to_string(index=False))
    print(f"(random PR-AUC baseline = {base_pr:.4f}); within-category ROC-AUC = {within_auc:.3f}")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"Wrote merchant_fraud_rate ({LABEL_DELAY_DAYS}-day delay) to {FEATURES_PATH} and {REPORT}")


if __name__ == "__main__":
    main()
