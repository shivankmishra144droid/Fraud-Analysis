---
tags: [results]
step: "1.2"
---
# Data profile: key numbers

Back to [[00 Home]] · Log: [[1.2 Data profile]] · Full report: `reports/data_profile.md`

| | Train file | Test file |
|---|---|---|
| Days | 537 | 194 |
| Transactions/day | 2,415 | **2,865** |
| Frauds/day | 14.0 | **11.1** |
| Fraud rate | 0.58% | 0.39% |

**Headline:** at 100 alerts a day, even a perfect model is at most **11.1% precise**.

Patterns (train file only):
- **Amount:** median fraud $396.50 vs median legit $47.28 (about 8×)
- **Night (22:00–04:00):** 24% of transactions but **85% of frauds**; hours 22–23 run at about 2.9% fraud vs about 0.1% in daytime
- **Category:** online shopping (`shopping_net` 1.76%), `misc_net` 1.45% and `grocery_pos` 1.41% are the riskiest
- **Bursts:** a card with fraud has a median of **10 frauds within 1.9 days**
- ⚠️ **Simulator artifact:** 762 of 983 cards (78%) see fraud at some point. In a real bank it's a small fraction, so card-level patterns here are much denser than reality. Say this in interviews.

![[fraud_by_hour.png]]
