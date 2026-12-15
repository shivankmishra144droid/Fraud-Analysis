---
tags: [concept]
---
# Parquet

## In one sentence
A **columnar**, compressed, typed file format: it stores each column together instead of each row together.

## Intuition
A CSV is text: every read re-parses `"36.0788"` into a number and has to guess types. Parquet stores the number as a number, with its type written in the file. Because columns sit together, a query that needs only `amt` and `is_fraud` reads just those two columns and skips the rest.

## Where it appears in this project
`data/processed/transactions.parquet`, written by `src/clean.py`:
- CSV 502 MB → Parquet **139 MB** (compression)
- Types are kept: `ts` stays a timestamp, `is_fraud` a small integer
- Every later step reads this file, not the CSVs

## Common mistakes / interview traps
- "Parquet is a database." No, it's a file format. DuckDB is the engine that queries it.
- Row-by-row appends are slow; Parquet is built for writing once and reading many times. (That's why live operational tables go to SQLite: [[Master Plan]] F6.)

## Related
- [[D03 Fix simulator quirks in cleaning]] · [[1.1 Clean]]
