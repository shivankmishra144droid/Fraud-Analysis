# 04 Model training, threshold & SHAP
**Status:** done · **Date:** 2026-12-16

## Overview
Trains the fraud model, decides how many transactions become alerts, and explains each alert in plain English. Output: the SQLite `alerts` table with score and three reasons.

## Why
A score alone is useless to an analyst. We need a model that clearly beats a simple baseline, a threshold that matches team capacity, and reasons an analyst (or regulator) can check.

## What changed
- `src/train.py`: logistic-regression baseline vs LightGBM vs LightGBM without the merchant rate. Test PR-AUC **0.512 → 0.967**.
- Final model is chosen on validation: the version *without* the merchant rate (equal or better, simpler).
- `src/threshold.py`: 100 alerts/day, set on validation. On test: 101.7 alerts/day, **recall 99.6%, precision 10.9%** (ceiling 11.1%).
- `src/explain.py`: SHAP top-3 reasons for 19,669 test alerts → `data/app.sqlite`.
- 48 tests pass.

## Architectural decisions
- **Decision:** LightGBM. **Alternatives:** logistic regression. **Reason / trade-off:** it captures interactions (big amount *and* night) and handles missing values; harder to explain, hence SHAP.
- **Decision:** threshold from capacity, on validation. **Alternatives:** 0.5, or tuned on test. **Reason / trade-off:** banks staff a queue; test stays untouched.
- **Decision:** SQLite for alerts. **Alternatives:** DuckDB. **Reason / trade-off:** the API and app will both write; DuckDB allows one writer.

## Interview prep
**Main question:** How did you choose the alert threshold, and what did it achieve?
**Answer (30–45 sec):** "Not 0.5: the score isn't a calibrated probability and banks think in capacity. I assumed analysts review 100 alerts a day, found the score giving 100 a day on validation, then applied it unchanged to test. It caught 99.6% of fraud at 10.9% precision, which is almost the maximum possible, since only about 11 frauds happen a day. Most alerts are false alarms: that's the agent's job."
**Architectural follow-ups:**
- *Why PR-AUC, not ROC-AUC?* ROC-AUC is inflated by the huge number of easy legit rows (0.96 even for the baseline); PR-AUC focuses on the fraud class.
- *Why did the graph feature go?* Validation showed no gain, and the simpler model wins a tie.

**Procedural follow-ups:**
- *Is 0.967 too good?* Simulated fraud is clean (big amounts at night). Features are leakage-tested, the baseline sits far below, and we say "simulated" up front.
- *How do you know SHAP is right?* Contributions plus bias equal the raw score exactly; that's asserted.

## Gotchas
1. Capacity 25/day already catches 98%; 100/day mostly adds false alarms.
2. Alerts with near-zero scores get weak reasons ("amount $19.55"); the agent should close these.
