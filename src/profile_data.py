"""Step 1.2: profile the cleaned data and write reports/data_profile.md (+ two plots).

Run:  .venv\\Scripts\\python.exe -m src.profile_data

The point of this step is to know the problem's *shape* before modelling:
how rare fraud is, how many alerts per day an analyst team could see, and
which simple patterns (time of day, category, amount) already separate fraud.
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

DATA = Path("data/processed/transactions.parquet").as_posix()
REPORT = Path("reports/data_profile.md")
ALERTS_PER_DAY = 100  # the analyst-capacity assumption from the plan (step 1.8)


def q(sql: str):
    """Run SQL against the cleaned data (exposed as table `t`) and return a pandas DataFrame."""
    con = duckdb.connect()
    con.sql(f"CREATE VIEW t AS SELECT * FROM '{DATA}'")
    return con.sql(sql).df()


def precision_ceiling(frauds_per_day: float, alerts_per_day: float) -> float:
    """Best possible precision if a perfect model flagged every fraud first.

    With only `frauds_per_day` real frauds, at most that many of the
    `alerts_per_day` alerts can be true, so precision <= frauds / alerts.
    """
    return min(1.0, frauds_per_day / alerts_per_day)


def fmt(v) -> str:
    """Format one table cell: thousands separators for numbers, dates without a time."""
    if hasattr(v, "date") and hasattr(v, "hour"):  # a timestamp
        return str(v.date())
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def md(df) -> str:
    """DataFrame -> Markdown table (pandas' to_markdown needs an extra package, so do it by hand)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    overview = q("""
        SELECT source,
               count(*)                                    AS rows,
               sum(is_fraud)::INT                          AS frauds,
               round(100 * avg(is_fraud), 3)               AS fraud_pct,
               min(ts)::DATE                               AS first_day,
               max(ts)::DATE                               AS last_day,
               count(DISTINCT ts::DATE)                    AS days,
               round(count(*) / count(DISTINCT ts::DATE))  AS txns_per_day,
               round(sum(is_fraud) / count(DISTINCT ts::DATE), 1) AS frauds_per_day,
               count(DISTINCT cc_num)                      AS cards,
               count(DISTINCT merchant)                    AS merchants
        FROM t GROUP BY source ORDER BY first_day
    """)
    test = overview.set_index("source").loc["test"]
    ceiling = precision_ceiling(test["frauds_per_day"], ALERTS_PER_DAY)

    # Pattern sections below use the TRAIN file only. If we studied test-period patterns
    # and then designed features around them, we'd be "peeking" at the test set, and our
    # final test score would be optimistic. The overview above only counts rows/labels.
    amounts = q("""
        SELECT CASE is_fraud WHEN 1 THEN 'fraud' ELSE 'legit' END AS label,
               round(median(amt), 2) AS median_amt,
               round(avg(amt), 2)    AS mean_amt,
               round(quantile_cont(amt, 0.95), 2) AS p95_amt
        FROM t WHERE source = 'train' GROUP BY 1 ORDER BY 1
    """)

    by_category = q("""
        SELECT category, count(*) AS txns, sum(is_fraud)::INT AS frauds,
               round(100 * avg(is_fraud), 2) AS fraud_pct
        FROM t WHERE source = 'train' GROUP BY 1 ORDER BY fraud_pct DESC
    """)

    by_hour = q("""
        SELECT hour(ts) AS hour, count(*) AS txns, sum(is_fraud)::INT AS frauds,
               round(100 * avg(is_fraud), 2) AS fraud_pct
        FROM t WHERE source = 'train' GROUP BY 1 ORDER BY 1
    """)

    # Fraud comes in bursts per card: a stolen card is used many times in a few days.
    # This is why velocity features (txns in the last 1h/24h) should help.
    bursts = q("""
        WITH f AS (SELECT cc_num, min(ts) AS first_f, max(ts) AS last_f, count(*) AS n
                   FROM t WHERE is_fraud = 1 AND source = 'train' GROUP BY cc_num)
        SELECT count(*)                                         AS cards_with_fraud,
               (SELECT count(DISTINCT cc_num) FROM t WHERE source = 'train') AS cards_total,
               round(median(n), 1)                              AS median_frauds_per_card,
               round(median(epoch(last_f - first_f) / 86400), 1) AS median_burst_days
        FROM f
    """)

    # --- plots -------------------------------------------------------------
    Path("reports").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(by_hour["hour"], by_hour["fraud_pct"], color="#c0392b")
    ax.set(xlabel="Hour of day", ylabel="Fraud rate (%)", title="Fraud rate by hour of day")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig("reports/fraud_by_hour.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 4))
    cat = by_category.sort_values("fraud_pct")
    ax.barh(cat["category"], cat["fraud_pct"], color="#2c3e50")
    ax.set(xlabel="Fraud rate (%)", title="Fraud rate by merchant category")
    fig.tight_layout()
    fig.savefig("reports/fraud_by_category.png", dpi=120)

    # --- report ------------------------------------------------------------
    night = by_hour[(by_hour["hour"] >= 22) | (by_hour["hour"] < 4)]
    night_share = night["frauds"].sum() / by_hour["frauds"].sum()
    night_txn_share = night["txns"].sum() / by_hour["txns"].sum()

    REPORT.write_text(f"""# Data profile (step 1.2)

Generated by `src/profile_data.py` from `data/processed/transactions.parquet`.

## Overview
{md(overview)}

## Base-rate reality check
- Test period: **{test['txns_per_day']:,.0f} transactions/day**, of which **{test['frauds_per_day']} are fraud**.
- At a capacity of {ALERTS_PER_DAY} alerts/day, even a perfect model can reach at most
  **{ceiling:.1%} precision**: most alerts *must* be false alarms. Closing those quickly is the agent's job.
- Accuracy is useless here: predicting "never fraud" is {100 - test['fraud_pct']:.2f}% accurate on test.

## Patterns (train file only, so we don't peek at test)

### Amounts
{md(amounts)}

### Time of day
- Night (22:00-04:00) has **{night_txn_share:.0%} of transactions but {night_share:.0%} of frauds**.
- Plot: `reports/fraud_by_hour.png`

{md(by_hour)}

### Category
Plot: `reports/fraud_by_category.png`

{md(by_category)}

### Fraud bursts per card
{md(bursts)}

Fraud comes in bursts: a compromised card is hit several times within a few days,
which is the signal velocity features (step 1.4) are meant to catch.
""", encoding="utf-8")
    print(f"Wrote {REPORT}")
    print(overview.to_string(index=False))
    print(f"precision ceiling at {ALERTS_PER_DAY}/day: {ceiling:.1%}; night: {night_txn_share:.0%} of txns, {night_share:.0%} of frauds")
    print(amounts.to_string(index=False))
    print(by_category.head(5).to_string(index=False))
    print(bursts.to_string(index=False))


if __name__ == "__main__":
    main()
