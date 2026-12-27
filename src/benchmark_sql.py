
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/credit_risk.db"
REPORT_PATH = ROOT / "reports/database_query_plan_comparison.md"

SCAN_QUERY = """
SELECT disbursal_date_key,
       COUNT(*) AS loan_count,
       SUM(disbursed_amount) AS total_disbursed
FROM fact_loans NOT INDEXED
WHERE disbursal_date_key BETWEEN ? AND ?
GROUP BY disbursal_date_key
"""

INDEX_QUERY = """
SELECT disbursal_date_key,
       COUNT(*) AS loan_count,
       SUM(disbursed_amount) AS total_disbursed
FROM fact_loans INDEXED BY idx_fact_disbursal_date
WHERE disbursal_date_key BETWEEN ? AND ?
GROUP BY disbursal_date_key
"""


def get_plan(conn, query, params):
    rows = conn.execute(
        "EXPLAIN QUERY PLAN " + query, params
    ).fetchall()
    return [row[3] for row in rows]


def measure(conn, query, params, repeats=5):
    conn.execute(query, params).fetchall()

    start = time.perf_counter()

    for _ in range(repeats):
        conn.execute(query, params).fetchall()

    return (time.perf_counter() - start) / repeats


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    try:
        date_range = conn.execute("""
            SELECT MIN(disbursal_date_key),
                   MAX(disbursal_date_key)
            FROM fact_loans
        """).fetchone()

        if None in date_range:
            raise ValueError("No disbursal dates found.")

        scan_plan = get_plan(conn, SCAN_QUERY, date_range)
        index_plan = get_plan(conn, INDEX_QUERY, date_range)

        scan_time = measure(conn, SCAN_QUERY, date_range)
        index_time = measure(conn, INDEX_QUERY, date_range)

        report = f"""
# SQL Query Performance Comparison

## Methodology
The same date aggregation was executed using a forced table scan
and a forced disbursal-date index.

Date-key range: {date_range[0]} to {date_range[1]}

Each query was executed five times after a warm-up run.

## Full Table Scan

Average execution time: {scan_time:.6f} seconds

Query plan:
{chr(10).join("- " + line for line in scan_plan)}

## Indexed Query

Average execution time: {index_time:.6f} seconds

Query plan:
{chr(10).join("- " + line for line in index_plan)}

## Interpretation

The table-scan query prevents use of the date index.
The indexed query explicitly uses idx_fact_disbursal_date.

Execution times are environment-dependent. The query plans
confirm the access paths used by SQLite.
"""

        REPORT_PATH.write_text(report)

        print("Benchmark completed.")
        print(f"Table scan: {scan_time:.6f} seconds")
        print(f"Indexed:    {index_time:.6f} seconds")
        print("\nTable scan plan:")
        for line in scan_plan:
            print(line)

        print("\nIndexed plan:")
        for line in index_plan:
            print(line)

        print(f"\nReport saved to: {REPORT_PATH}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
