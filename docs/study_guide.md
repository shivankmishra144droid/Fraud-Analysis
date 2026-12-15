---
tags: [plan, study]
---
# Study Guide: what to read alongside the code

> Reading list to go with the build. Milestone notes are in `vault/Milestones/`.

**Budget:** about 20 minutes of reading per 1-hour session. Read **just in time**: only the block for the step you're on, not everything up front. The vault notes come first because they're about *your* code; outside sources add depth.

---

## 1. The routine for every step (in this order)

1. **Milestone note** (`vault/Milestones/…`): overview, why, decisions.
2. **The code itself:** open the `.py` file and read it top to bottom. Every comment explains a *why*. If a line isn't obvious, look it up before moving on.
3. **Architectural decisions** in the note: interviews are about the alternatives you rejected.
4. **Glossary** lines for any new term.
5. **Answer the main question out loud** without looking, then check the note.
6. **Once a week:** answer, out loud, the [[Interview Q&A]] questions that the week's steps unlocked. Record yourself; 60–90 seconds per answer.

---

## 2. Outside reading, by phase

⭐ = read it. The rest = if you have time, or if the topic comes up in an interview loop.

### Phase 1: data, features, model (now)
| When | Read | Why |
|---|---|---|
| Now (1.3–1.5) | ⭐ **Fraud Detection Handbook** (Le Borgne et al., free online: *"Reproducible Machine Learning for Credit Card Fraud Detection – Practical Handbook"*), chapters on **feature transformation**, **validation strategies** and **performance metrics** | The closest match to this project: card-fraud features, time-based validation with a label delay, precision-at-top-k. It's written by researchers who worked with a real payment company. |
| 1.4 | pandas docs: `groupby().rolling()` with time windows, `shift`, `expanding` | The exact tools behind point-in-time features |
| 1.6–1.7 | ⭐ **StatQuest** (YouTube): "Logistic Regression", "Gradient Boost Part 1–2", "ROC and AUC" | Clear intuition in 10–20 minutes each |
| 1.7 | ⭐ **Google ML Crash Course**: the "Classification" (precision, recall, ROC/AUC) and "imbalanced datasets" sections | Short, standard definitions you can quote |
| 1.7 | Saito & Rehmsmeier (2015), *"The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets"*: abstract + figures only | The citation behind "why PR-AUC" |
| 1.7 | LightGBM docs: "Parameters" (`scale_pos_weight`, `num_leaves`, `learning_rate`, early stopping) | Know what each parameter you set does |
| 1.9 | ⭐ **Interpretable Machine Learning** (Christoph Molnar, free online): chapters on **Shapley values** and **SHAP** | The standard explanation of what a SHAP value means |

### Phase 2: the agent
| Read | Why |
|---|---|
| ⭐ Anthropic, *"Building effective agents"* (engineering blog) | Workflows vs agents, tool use, when *not* to use an agent: great interview framing |
| Ollama docs: tool calling + structured outputs | The exact API you'll call |
| ⭐ **OWASP Top 10 for LLM Applications**: LLM01 Prompt Injection, plus sensitive-information disclosure | The vocabulary for step 2.5–2.6 guardrails |
| BM25 (Wikipedia "Okapi BM25" is enough) | Know the formula's idea: term frequency, inverse document frequency, length normalisation |

### Phase 3: API + app
| Read | Why |
|---|---|
| ⭐ FastAPI official tutorial: "First steps", "Request body", "Testing" | Exactly what `api.py` uses |
| Streamlit docs: "Main concepts" + session state | The review app |
| An article on **Population Stability Index (PSI)** + "training-serving skew" (Google's *Rules of ML*, rule on skew) | Monitoring tab and step 3.1 |

### Phase 4: evaluation
| Read | Why |
|---|---|
| ⭐ Hamel Husain, *"Your AI Product Needs Evals"* (blog) | How practitioners evaluate LLM features, close to what 4.1–4.4 does |
| Eugene Yan's writing on LLM-as-judge / evals (blog) | Why you validate the judge against human labels first |
| Cohen's kappa (any short explainer) | Agreement beyond chance, for step 4.4 |

### Domain knowledge (spread across weeks, ~10 min each)
- How card fraud works: card-not-present vs card-present, account takeover, chargebacks (why **labels arrive late**)
- What a fraud analyst / alert queue does day to day (search "fraud operations alert triage")
- Model risk / explainability expectations in banks (e.g. why reason codes exist: adverse-action notices in credit)

---

## 3. What NOT to spend time on
- Deep math of gradient boosting or Shapley proofs. Intuition plus "what it means for this alert" is what interviews test.
- Other models (XGBoost vs CatBoost debates, neural networks). Knowing **why LightGBM beat your baseline, with your numbers**, is worth more.
- LangChain / agent frameworks. We deliberately use a plain loop you can explain.

---

## 4. Self-test checkpoints
| After | You should be able to, without notes |
|---|---|
| Phase 1 | Draw the pipeline; explain leakage in 3 kinds with an example of each; say your PR-AUC and why not accuracy; explain one alert's 3 SHAP reasons |
| Phase 2 | Walk through one agent run step by step; explain the masking and injection defences |
| Phase 3 | Explain how a transaction gets scored in real time and how you know online = offline features |
| Phase 4 | Give the headline result as raw counts ("x of y frauds wrongly closed") and its limitations |
