# 02 Time-based split
**Status:** done · **Date:** 2026-12-16

## Overview
Labels every transaction train, validation or test **by date**. Train fits the model, validation tunes it (early stopping, threshold), and test is used once for the final numbers.

## Why
A deployed model always scores the future. A random split trains on December and tests on January, and scatters one stolen card's fraud burst across train and test. Both inflate scores.

## What changed
- `src/split.py`: `assign_split()` plus assertions that the periods are ordered and don't overlap; writes `reports/split.md`.
- Train: up to 2020-03-31, 1,097,693 rows, 6,343 frauds.
- Validation: 2020-04-01 → 06-21, 198,982 rows, 1,163 frauds.
- Test: the Kaggle test file, to 2020-12-31, 555,719 rows, 2,145 frauds.
- 4 new tests (including the midnight boundary); 26 in total.

## Architectural decisions
- **Decision:** time-based split. **Alternatives:** random 70/15/15. **Reason / trade-off:** mirrors deployment. We accept a different fraud rate in test.
- **Decision:** compute features on combined data, then split. **Alternatives:** per file. **Reason / trade-off:** otherwise test customers look brand-new. It's not leakage, because features only look backwards.

## Interview prep
**Main question:** Why did you split by time instead of at random?
**Answer (30–45 sec):** "In production the model always scores future transactions. I trained up to March 2020, validated April to June, and tested on the last six months. A random split would let the model learn from later data and spread one card's fraud burst across train and test, so it would partly recognise test cases. Features are computed over the whole timeline first, so December customers keep their 2019 history; then splits are assigned."
**Architectural follow-ups:**
- *Isn't computing on all the data leakage?* No. Each feature only uses earlier rows; the split decides training rows, not visible history.
- *How would you retrain in production?* Monthly on a rolling window, validating on the latest month.
- *What about label delay?* Late-March labels wouldn't be confirmed yet. Handled in the merchant feature (30-day delay) and noted as a limitation.

**Procedural follow-ups:**
- *How did you check it?* Ordering assertions plus a test at the exact boundary second.
- *What did it reveal?* Test fraud (0.39%) is below train (0.58%): a real shift that random splits hide.

## Gotchas
1. The same customers appear in every split (only 16 of 924 test cards are new). Say it.
2. The test period includes the holidays and has a lower fraud rate; expect metrics to differ from validation.
