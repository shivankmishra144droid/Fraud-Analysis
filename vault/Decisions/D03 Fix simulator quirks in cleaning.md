---
tags: [decision]
id: D03
date: 2026-12-15
step: "1.1"
---
# D03 Fix simulator quirks in cleaning

Back to [[Master Plan]] · Log: [[1.1 Clean]]

## Context
Two problems in the raw data that we confirmed with SQL, not assumed:
1. **100% of merchant names start with `fraud_`** (e.g. `fraud_Rippin, Kub and Mann`), legitimate merchants included. It comes from how the Sparkov simulator names merchants; it says nothing about fraud. But an LLM reading "fraud_…" in an alert would treat it as evidence.
2. **`unix_time` doesn't match `trans_date_trans_time`.** The first row is 2019-01-01, but its `unix_time` (1325376018) is 2012-01-01. The gap is about 7 years, and it isn't even constant (it drifts by up to a day), so `unix_time` can't be trusted.

Also dropped: the unnamed first column (just the row number from when the CSV was written).

## Options considered
1. Leave the raw data as is and handle the quirks later in each script. That means repeated fixes, and it's easy to forget one.
2. **Fix them once, in the cleaning step,** so everything downstream reads clean data. ✅

## Decision
`src/clean.py` strips `^fraud_` (only at the **start** of the name, via a regex), drops `unix_time` and the index column, and uses `trans_date_trans_time` (renamed `ts`) as the only clock.

## Why
One place to fix, one place to explain. Every later step (features, model, agent) inherits clean data.

## Trade-off we accept
We trust `trans_date_trans_time` over `unix_time`. We checked it's the consistent one: its range fits the documented dataset period, and the train file ends exactly where the test file begins.

## Interview answer
> "Before modelling I profiled the raw data and found two simulator artifacts: every merchant name was prefixed 'fraud_', which would bias the LLM agent, and the unix timestamp was offset by about seven years. I fixed both in a single cleaning step and wrote tests for it."
