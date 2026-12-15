# Glossary

One line per concept, alphabetical. Added to as milestones introduce new terms.

- **Base rate:** how common the positive class is (fraud is 0.39% of test transactions); it caps the precision any model can reach.
- **Class imbalance:** one class is far rarer than the other, so a model that always says "legit" is 99.6% accurate and useless; use PR-AUC and precision/recall, never accuracy.
- **Data leakage:** the model uses information it wouldn't have at prediction time (future rows, unconfirmed labels, test-set tuning), so offline scores look better than production.
- **Deterministic ordering:** sorting with a tie-breaker (`ORDER BY ts, trans_num`) so every run produces identical output.
- **Distribution shift:** the data changes over time (test fraud rate 0.39% vs train 0.58%); time splits reveal it, random splits hide it.
- **Parquet:** a columnar, compressed, typed file format; faster and smaller than CSV, built for write-once, read-many.
- **Peeking at the test set:** any choice made after looking at test data (features, threshold, model) inflates the final score; use validation to choose, test to report once.
- **Precision ceiling:** frauds per day ÷ alerts per day; the best precision even a perfect model can reach (11.1% at 100 alerts/day here).
- **Time-based split:** train on the past, validate on the recent past, test on the future, mirroring how a deployed model is used.
- **Validation set:** data held out from training, used for tuning decisions (early stopping, threshold) so the test set stays untouched.
- **Virtual environment:** a project-private Python with its own packages (`.venv`), rebuilt anywhere from `requirements.txt`.
