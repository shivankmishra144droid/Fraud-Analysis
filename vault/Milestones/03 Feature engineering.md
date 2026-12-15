# 03 Feature engineering
**Status:** done · **Date:** 2026-12-16

## Overview
Turns each transaction into 12 model inputs (amount vs the card's history, recent velocity, novelty, time, age, category, merchant fraud rate), each using only information available *before* the transaction.

## Why
If a feature peeks at the future (a card's overall average, a fraud label confirmed weeks later), offline scores look brilliant and production collapses.

## What changed
- `src/features.py`: card-history, velocity, novelty, time and age features (18 s for 1.85M rows).
- `src/graph_features.py`: smoothed merchant fraud rate with a 30-day label delay, plus card–merchant graph stats.
- Train means for fraud vs legit: amount vs average **6.9× vs 1.0**; night 85% vs 23%; 1h count 0.68 vs 0.19.
- 13 new tests (39 in total), including "add a future transaction → past features unchanged".

## Architectural decisions
- **Decision:** cumulative sums minus the current row, and rolling windows with `closed="left"`. **Alternatives:** whole-history aggregates. **Reason / trade-off:** strictly past-only.
- **Decision:** count fraud labels only after a 30-day delay. **Alternatives:** use every earlier label. **Reason / trade-off:** matches when chargebacks are confirmed; the feature reacts slower.
- **Decision:** a card's first transaction gets "missing" for amount vs average, and the rate is smoothed toward the global rate. **Alternatives:** fill with 1.0, raw rate. **Reason / trade-off:** "unknown" isn't "typical"; small merchants don't get extreme rates.

## Interview prep
**Main question:** How did you make sure your features didn't leak future information?
**Answer (30–45 sec):** "Every feature is point-in-time: for a transaction I only use the same card's earlier transactions. For the merchant fraud rate I added a 30-day label delay, because banks confirm fraud weeks later. A test proves it: inserting a future transaction leaves earlier features unchanged."
**Architectural follow-ups:**
- *How would this run in real time?* Keep per-card state (recent transactions, running sums) in memory or a feature store, updated as transactions arrive.
- *Why smoothing?* With 3 transactions and 1 fraud the raw rate is 33%. The prior pulls it toward the base rate until there's evidence.

**Procedural follow-ups:**
- *How did you test it?* A hand-computed card plus the future-insert test.
- *Did the graph feature help?* Alone it scores ROC-AUC 0.71, but within a category it's 0.48, no better than random. It only repeats category. The model ablation will confirm.

## Gotchas
1. Distance is useless: 76 km for fraud and legit alike.
2. The graph is unrealistically dense (each card visits about 500 of 693 merchants), so label delay barely matters here.
