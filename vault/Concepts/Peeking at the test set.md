---
tags: [concept]
---
# Peeking at the test set

## In one sentence
Any decision you make after looking at test data (a feature, a threshold, a hyperparameter) quietly tunes the model to that data, so the final test score is too optimistic.

## Intuition
A student who has seen the exam paper scores higher, and the score no longer measures what they learned. The test set is the exam: look at it **once**, at the end.

## Where it appears in this project
- [[1.2 Data profile]]: pattern analysis (amount, hour, category, bursts) uses the **train file only**. The overview only counts rows and labels per file.
- Step 1.8: the alert threshold is chosen on **validation**, not test ([[Master Plan]] F1).
- Step 1.7: early stopping uses validation.

## Common mistakes / interview traps
- Running EDA on all the data, then "discovering" features that match the test period.
- Trying 20 models and reporting the best *test* score. Use validation to choose, and test to report.

## Related
- Data leakage (step 1.3) · [[Class imbalance]]
