---
tags: [decision]
id: D01
date: 2026-12-15
step: "0.1"
---
# D01 Own git repo for the project

Back to [[Master Plan]] · Log: [[0 Setup]]

## Context
Before setup, the nearest git repo was the **whole home folder** (`C:/Users/Shivank`). Any `git add .` from there could have picked up `.ssh` keys, `AppData`, browser data and so on. Tools that install git hooks (Graphify) would have installed them there too.

## Options considered
1. **Use the home-folder repo.** Nothing to set up, but the project history is mixed with your whole user profile, and it's easy to commit secrets by accident.
2. **A nested repo inside `Fraud alert/`.** Git always uses the *nearest* `.git` folder going upward, so the project gets its own clean history.

## Decision
`git init -b main` inside `Fraud alert/`, plus a `.gitignore` that excludes data, the venv, local databases, logs and secrets (`kaggle.json`, `.env`).

## Why
Isolation and safety. The repo contains only what you mean to publish.

## Trade-off we accept
The home-folder repo still exists and lists this folder as untracked. That's harmless, but see open question 5 in the [[Master Plan]].

## Interview answer
> "I gave the project its own repo with a strict `.gitignore`: raw data, environments and credentials are never committed. The dataset is downloaded with a documented command instead."
