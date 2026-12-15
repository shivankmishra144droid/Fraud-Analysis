"""Step 1.1: load the raw Kaggle CSVs, fix simulator quirks, save one time-sorted Parquet file.

Run:  .venv\\Scripts\\python.exe -m src.clean

Why one combined file (vault/Milestones/02 Time-based split.md): customers in fraudTest have history in
fraudTrain. Features like "average amount so far" must see that history, so we keep
both files together, sorted by time, and split by date later.
"""
from pathlib import Path

import duckdb

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/transactions.parquet")

CLEAN_SQL = """
SELECT
    trans_num,                                  -- unique transaction id
    trans_date_trans_time AS ts,                -- the real timestamp; see unix_time note below
    cc_num,
    -- Every merchant in this simulated data starts with "fraud_" (a Sparkov artifact,
    -- not a signal). The LLM agent would read it as evidence, so strip it (D03).
    regexp_replace(merchant, '^fraud_', '') AS merchant,
    category,
    amt,
    first, last, gender, street, city, state, zip,
    lat, long, city_pop, job, dob,
    merch_lat, merch_long,
    is_fraud::TINYINT AS is_fraud,
    source                                      -- 'train' or 'test': which Kaggle file
    -- Dropped: the unnamed index column (just a row number) and unix_time, which is
    -- shifted ~7 years from trans_date_trans_time (2012 vs 2019), so it is unreliable.
FROM (
    SELECT *, 'train' AS source FROM read_csv('{train}')
    UNION ALL
    SELECT *, 'test'  AS source FROM read_csv('{test}')
)
-- Sort by time; trans_num breaks ties so the order is the same on every run.
ORDER BY ts, trans_num
"""


def build_clean_table(train_csv: Path, test_csv: Path) -> duckdb.DuckDBPyRelation:
    """Return the cleaned, combined, time-sorted transactions as a DuckDB relation."""
    sql = CLEAN_SQL.format(train=train_csv.as_posix(), test=test_csv.as_posix())
    return duckdb.sql(sql)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table = build_clean_table(RAW_DIR / "fraudTrain.csv", RAW_DIR / "fraudTest.csv")
    table.write_parquet(OUT_PATH.as_posix())

    # Sanity check: no rows lost or duplicated on the way to Parquet.
    raw_rows = duckdb.sql(
        f"SELECT count(*) FROM read_csv(['{(RAW_DIR / 'fraudTrain.csv').as_posix()}', "
        f"'{(RAW_DIR / 'fraudTest.csv').as_posix()}'])"
    ).fetchall()[0][0]  # DuckDB 2.x: relations have fetchall(), not fetchone()
    out_rows = duckdb.sql(f"SELECT count(*) FROM '{OUT_PATH.as_posix()}'").fetchall()[0][0]
    assert raw_rows == out_rows, f"row count changed: {raw_rows} -> {out_rows}"

    print(f"Wrote {out_rows:,} rows to {OUT_PATH}")
    print(duckdb.sql(
        f"SELECT source, count(*) AS rows, sum(is_fraud) AS frauds, min(ts) AS first_ts, max(ts) AS last_ts "
        f"FROM '{OUT_PATH.as_posix()}' GROUP BY source ORDER BY first_ts"
    ).df().to_string(index=False))  # .df() = plain-text table; DuckDB's box drawing breaks the Windows console


if __name__ == "__main__":
    main()
