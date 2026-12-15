# Glossary

One line per concept, alphabetical. Added to as milestones introduce new terms.

- **Ablation:** retrain without one feature to measure what it adds (the merchant rate added nothing, so it was dropped).
- **Base rate:** how common the positive class is (fraud is 0.39% of test transactions); it caps the precision any model can reach.
- **Bipartite graph:** a graph with two node types where edges only join different types (cards ↔ merchants); used to find compromised merchants or fraud rings.
- **Capacity-based threshold:** pick the score cut-off that yields the number of alerts the team can review per day, rather than 0.5.
- **Class imbalance:** one class is far rarer than the other, so a model that always says "legit" is 99.6% accurate and useless; use PR-AUC and precision/recall, never accuracy.
- **Data leakage:** the model uses information it wouldn't have at prediction time (future rows, unconfirmed labels, test-set tuning), so offline scores look better than production.
- **Deterministic ordering:** sorting with a tie-breaker (`ORDER BY ts, trans_num`) so every run produces identical output.
- **Distribution shift:** the data changes over time (test fraud rate 0.39% vs train 0.58%); time splits reveal it, random splits hide it.
- **Early stopping:** stop adding trees when the validation score hasn't improved for N rounds, to avoid overfitting.
- **Gradient boosting (LightGBM):** many small decision trees added one at a time, each correcting the previous ones' errors.
- **Haversine distance:** distance between two lat/long points along the Earth's surface, not a flat-map straight line.
- **Label delay:** the time until a fraud label is confirmed (chargebacks take weeks); features may only use labels older than this delay.
- **Logistic regression:** a linear model that outputs a probability; the simple baseline the main model must beat.
- **Parquet:** a columnar, compressed, typed file format; faster and smaller than CSV, built for write-once, read-many.
- **Peeking at the test set:** any choice made after looking at test data (features, threshold, model) inflates the final score; use validation to choose, test to report once.
- **Point-in-time correctness:** each feature uses only data available before the moment of prediction.
- **PR-AUC (average precision):** area under the precision–recall curve; focuses on the rare class, unlike ROC-AUC, which easy negatives inflate.
- **Precision ceiling:** frauds per day ÷ alerts per day; the best precision even a perfect model can reach (11.1% at 100 alerts/day here).
- **Reason codes:** the top features that pushed one prediction toward fraud, shown in plain English to analysts.
- **scale_pos_weight / class weights:** make each fraud count more during training so the model doesn't ignore the rare class.
- **SHAP value:** one feature's contribution to one prediction; bias + all contributions = the model's raw score.
- **Smoothing (Bayesian prior):** blend a raw rate with a global rate, weighted by sample size, so small samples don't produce extreme values.
- **Time-based split:** train on the past, validate on the recent past, test on the future, mirroring how a deployed model is used.
- **Validation set:** data held out from training, used for tuning decisions (early stopping, threshold) so the test set stays untouched.
- **Velocity features:** counts or sums of a card's activity in recent time windows (last 1h/24h); stolen cards are used in quick bursts.
- **Virtual environment:** a project-private Python with its own packages (`.venv`), rebuilt anywhere from `requirements.txt`.
