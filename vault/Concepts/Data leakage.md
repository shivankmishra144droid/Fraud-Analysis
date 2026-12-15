---
tags: [concept]
---
# Data leakage

## In one sentence
The model gets information during training (or in its features) that it **would not have at the moment it makes a real prediction**, so offline scores look great and production scores collapse.

## Intuition (with a tiny example)
Predicting tomorrow's weather using a feature called "did it rain tomorrow": 100% accurate offline, useless in reality. Real leakage is subtler:
- A feature "card's average amount" computed over **all** of the card's transactions includes the future.
- "Merchant fraud rate" counting a fraud from 5 minutes ago, which the bank won't confirm for weeks.

## The three kinds we guard against in this project
| Kind | Example | Guard |
|---|---|---|
| **Split leakage** | Random split puts future rows in train | Time split ([[D04 Time-based split on combined data]]) |
| **Feature leakage** | Rolling window that includes the current or a future row | `shift(1)`, `closed="left"`, a test that adding a future row changes nothing (step 1.4) |
| **Label leakage** | Using labels that aren't known yet | 30-day label delay (D05, step 1.5) |
| **Decision leakage** | Choosing the threshold on test | Threshold on validation (D06, step 1.8); see [[Peeking at the test set]] |

## Common mistakes / interview traps
- Thinking "time split" alone prevents leakage. It doesn't fix features that look into the future.
- Fitting a scaler or encoder on all the data before splitting. Fit on train only.

## Related
- [[Peeking at the test set]] · [[Class imbalance]]
