---
tags: [concept]
---
# Virtual environment

## In one sentence
A private folder (`.venv/`) with its own Python and packages, so this project's libraries don't clash with other projects or the system Python.

## Intuition
Project A needs pandas 2, project B needs pandas 3. Installed globally, one of them breaks. With a venv each project has its own copy.

## Where it appears in this project
- `.venv/` (gitignored: it's big and machine-specific)
- `requirements.txt`: the list used to rebuild the venv anywhere
- Run things with `.venv\Scripts\python.exe ...`, or activate with `.venv\Scripts\Activate.ps1`

## Common mistakes / interview traps
- Committing the venv to git (don't; commit `requirements.txt` instead).
- Installing with the global `pip` while thinking you're inside the venv. Check with `python -c "import sys; print(sys.prefix)"`.

## Related
- [[D02 Python 3.11 and uv]]
