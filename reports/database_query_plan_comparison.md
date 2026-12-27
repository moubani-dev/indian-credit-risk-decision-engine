
# SQL Query Performance Comparison

## Methodology
The same date aggregation was executed using a forced table scan
and a forced disbursal-date index.

Date-key range: 20180801 to 20181130

Each query was executed five times after a warm-up run.

## Full Table Scan

Average execution time: 0.080818 seconds

Query plan:
- SCAN fact_loans
- USE TEMP B-TREE FOR GROUP BY

## Indexed Query

Average execution time: 0.040919 seconds

Query plan:
- SEARCH fact_loans USING INDEX idx_fact_disbursal_date (disbursal_date_key>? AND disbursal_date_key<?)

## Interpretation

The table-scan query prevents use of the date index.
The indexed query explicitly uses idx_fact_disbursal_date.

Execution times are environment-dependent. The query plans
confirm the access paths used by SQLite.
