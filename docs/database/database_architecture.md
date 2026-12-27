
# Database Architecture

## 1. Database Design
The project uses SQLite and a dimensional star schema.
The central fact table is fact_loans.

## 2. Dimension Tables
- dim_branch
- dim_dealer
- dim_employee
- dim_manufacturer
- dim_state
- dim_date
- dim_bureau_band

## 3. Supporting Tables
- model_scores: Stores model predictions.
- policy_runs: Stores policy simulation results.
- audit_log: Stores database change history.

## 4. Data Separation
The dataset_split column distinguishes training and testing records.
Training records contain the observed loan_default target.
Testing records retain a NULL target.

## 5. Indexing
Seven indexes support analytical queries and joins.

## 6. Audit Mechanism
An AFTER UPDATE trigger records selected changes
to fact_loans in the audit_log table.

## 7. Referential Integrity
Primary keys, foreign keys and CHECK constraints
help maintain database consistency.
