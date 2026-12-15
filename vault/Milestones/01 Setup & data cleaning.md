# 01 Setup & data cleaning
**Status:** done · **Date:** 2026-12-16

## Overview
Sets up the project and turns the two raw Kaggle CSVs into one clean, time-sorted Parquet file that every later step reads, then profiles the data.

## Why
Simulator artifacts would mislead the model and the LLM. The base rate decides which metrics make sense.

## What changed
- Own git repo (data and secrets never committed); Python 3.11 venv with 16 pinned packages.
- `src/clean.py` → `transactions.parquet`: 1,852,394 rows (502 MB CSV → 139 MB), with a row-count check.
- `src/profile_data.py` → `reports/data_profile.md` and two plots.
- Test period: 2,865 transactions and 11.1 frauds a day, so **precision is capped at 11.1% at 100 alerts/day**.
- Night has 24% of transactions but 85% of fraud. Median fraud is $397 against $47 for legit.

## Architectural decisions
- **Decision:** own repo inside the project. **Alternatives:** the home-folder repo. **Reason / trade-off:** isolated history, so `.ssh` can't be committed by accident.
- **Decision:** Python 3.11, pinned versions. **Alternatives:** 3.14, unpinned. **Reason / trade-off:** ML wheels lag new releases; pinning keeps metrics reproducible.
- **Decision:** study patterns on the train file only. **Alternatives:** all the data. **Reason / trade-off:** features shaped by test-period patterns would inflate the score.

## Interview prep
**Main question:** What did you check in the data before modelling, and what did you find?
**Answer (30–45 sec):** "I profiled it with SQL first. Fraud is about 11 a day out of nearly 2,900 transactions, so at 100 alerts a day even a perfect model is at most 11% precise. So accuracy is useless. I also found two simulator artifacts, a 'fraud_' prefix on every merchant and a unix timestamp seven years off, and fixed both in one tested cleaning step."
**Architectural follow-ups:**
- *Why Parquet, not CSV?* It's columnar, typed and compressed: 3.6× smaller and faster to read.
- *Why combine both files?* Test customers' history is in the train file.
- *How would it scale?* Same SQL on Spark/BigQuery, with Parquet partitioned by date.

**Procedural follow-ups:**
- *How did you verify cleaning?* A row-count assertion plus 6 tests on tiny hand-made CSVs.
- *What went wrong?* DuckDB 2.x removed `fetchone()`. That's a live example of why versions are pinned.

## Gotchas
1. Every merchant name starts with `fraud_`; stripped, so the LLM doesn't treat it as evidence.
2. `unix_time` is about 7 years off; dropped.
3. 78% of cards see fraud, which is unrealistic. Results will look better than on real bank data.
