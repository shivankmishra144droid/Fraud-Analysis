# Fraud Alert Investigation Assistant

A LightGBM fraud model flags suspicious card transactions in real time (FastAPI).
SHAP turns each score into plain-English reasons.
A local LLM agent (Ollama) investigates each alert with read-only tools and drafts a cited case note.
An analyst reviews it in Streamlit and decides: the human keeps the final call.
Built on a public simulated dataset (1.85M transactions), with leakage-safe features and honest evaluation.

## Milestones
| # | Milestone | Status |
|---|---|---|
| 01 | [[01 Setup & data cleaning]] | ✅ done |
| 02 | [[02 Time-based split]] | ✅ done |
| 03 | Feature engineering (point-in-time + merchant graph) | 🔨 in progress (1.4 done) |
| 04 | Model training, threshold & SHAP reasons | planned |
| 05 | Agent: tools, loop & guardrails | planned |
| 06 | Real-time API & analyst app | planned |
| 07 | Evaluation (hand labels, prompts, LLM judge) | planned |
| 08 | Polish: README, demo, resume | planned |

Also: [[Interview Q&A]] · [[Glossary]]
