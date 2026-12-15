# Fraud Alert Investigation Assistant

A fraud model flags suspicious card transactions. An LLM agent investigates each alert the way a bank's fraud analyst would and drafts a cited case note. **A human makes the final decision.**

> **Data:** Real transaction data is confidential, so this uses a public **simulated** dataset (Kaggle "Credit Card Transactions Fraud Detection", Sparkov simulator). The pipeline would work the same way on a bank's data.

**Status:** in progress. See `vault/00 Home.md`.

## Setup
```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```
Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle (dataset `kartik2112/fraud-detection`) into `data/raw/`.

## Project notes
Milestone notes (design decisions, interview prep) and a glossary live in the Obsidian vault in `vault/`. Start at `vault/00 Home.md`.
