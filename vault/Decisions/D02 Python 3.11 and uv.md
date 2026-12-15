---
tags: [decision]
id: D02
date: 2026-12-15
step: "0.2"
---
# D02 Python 3.11 and uv

Back to [[Master Plan]] · Log: [[0 Setup]] · Concept: [[Virtual environment]]

## Context
Your machine has Python 3.14 (the default `py`) and 3.11. ML libraries with compiled code (LightGBM, SHAP) publish prebuilt "wheels" for a new Python version months after it comes out. Without a wheel, pip tries to compile from source, which usually fails on Windows.

## Options considered
1. **Python 3.14.** Newest, but there's a risk of missing wheels and odd failures.
2. **Python 3.11.** Mature; every library here has wheels for it. ✅
3. **Conda.** Handles compiled libraries well but is heavy, and the project doesn't need it.

Tool: **uv** rather than plain pip, because it's much faster, already installed, and creates the venv with a specific Python version in one command.

## Decision
`uv venv --python 3.11 .venv`, and `requirements.txt` pins the exact version of each top-level package.

## Why pin versions
Results such as PR-AUC must be reproducible. A new LightGBM or pandas release can change defaults and so change your numbers. Pinning means anyone who clones the repo gets the same environment.

## Trade-off we accept
Only top-level packages are pinned (readable), not every sub-dependency (a full lock file). That's fine for a portfolio project; a production system would use `uv lock`.

## Interview answer
> "I pinned Python 3.11 and exact package versions so results are reproducible; ML libraries lag on new Python versions, so I chose a mature one deliberately."
