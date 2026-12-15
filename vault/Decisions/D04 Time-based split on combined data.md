---
tags: [decision]
id: D04
date: 2026-12-16
step: "1.3"
---
# D04 Time-based split on combined data

Back to [[Master Plan]] · Log: [[1.3 Time split]] · Concept: [[Data leakage]]

## Context
We need three sets: **train** (fit the model), **validation** (early stopping, choosing the threshold) and **test** (report the final numbers once). How we cut them decides whether the test score means anything.

## Options considered
1. **Random split (e.g. 70/15/15 of rows).** The default in tutorials.
   - ❌ The model trains on December 2020 and is tested on January 2020: it sees the future.
   - ❌ A stolen card's 10-fraud burst gets scattered across train and test, so the model "recognises" a burst it partly trained on.
   - Result: inflated scores that don't hold up in production.
2. **Split each Kaggle file separately and compute features per file.**
   - ❌ A test-period customer would have no history, so `amt_vs_avg`, `new_merchant` etc. would say "brand-new customer" for everyone on day one of the test period.
3. **Time-based split, applied *after* computing features on the combined, time-sorted data.** ✅

## Decision
| Split | Period | Rows | Frauds |
|---|---|---|---|
| train | 2019-01-01 → 2020-03-31 | 1,097,693 (59%) | 6,343 |
| validation | 2020-04-01 → 2020-06-21 12:13 | 198,982 (11%) | 1,163 |
| test | 2020-06-21 12:14 → 2020-12-31 (the Kaggle test file) | 555,719 (30%) | 2,145 |

`src/split.py::assign_split` labels rows. Features are computed on all rows first, and a row's split label never cuts off the history behind it.

## Why
It mirrors deployment: train on the past, tune on the recent past, then face the future you've never seen. The test boundary is the dataset author's own file boundary, so it isn't a date we picked to flatter the results.

## Trade-offs we accept
- **Same customers everywhere:** only 16 of 924 test cards are new. We measure "future transactions of known customers", not "new customers". That's realistic for a card issuer, but worth saying.
- **Distribution shift:** the test fraud rate (0.39%) is lower than train (0.58%), and test includes the holiday season. A time split *shows* this honestly; a random split would hide it.
- **No label-delay gap** between train and validation: in reality, fraud labels for the last weeks of March wouldn't be confirmed yet on 1 April. We apply label delay where it matters most, the merchant fraud-rate feature (D05), and mention the rest as a limitation.

## Interview answer
> "I split by time, not at random: train up to March 2020, validate April to June, test on the last six months. I computed features on the full timeline first, so test customers keep their history, then assigned splits. A random split would let the model see the future and spread one card's fraud burst across train and test, inflating results."
