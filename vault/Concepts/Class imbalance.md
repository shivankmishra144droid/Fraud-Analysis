---
tags: [concept]
---
# Class imbalance

## In one sentence
One class (fraud) is far rarer than the other (legit), here 0.39% of test transactions, so naive models and naive metrics are misleading.

## Intuition (with a tiny example)
1,000 transactions, 4 frauds. A model that **always says "legit"** is 99.6% accurate and completely useless: it catches zero fraud. Accuracy rewards ignoring the rare class.

## Where it appears in this project
- **Metrics:** we never report accuracy. We use PR-AUC and precision/recall at the alert threshold. See [[PR-AUC vs ROC-AUC]] (step 1.7).
- **Training:** LightGBM's `scale_pos_weight` and logistic regression's `class_weight="balanced"` make each fraud count more during training (steps 1.6–1.7).
- **Operations:** with ~11 frauds/day and 100 alerts/day, precision is capped at ~11% ([[Data profile]]). Most alerts are false alarms by construction, which is why the agent exists.

## Common mistakes / interview traps
- Reporting accuracy.
- Oversampling (e.g. SMOTE) **before** splitting, so copies of the same fraud end up in train and test. (We don't oversample; we weight.)
- Picking a 0.5 threshold. With imbalance, the threshold comes from capacity (step 1.8).

## Related
- [[Data profile]] · [[1.2 Data profile]]
