
from pathlib import Path

# Create documentation directory
docs = Path("docs/database")
docs.mkdir(parents=True, exist_ok=True)

# 1. Database architecture documentation
architecture = """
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
"""

# 2. Entity Relationship Diagram
er_diagram = """
# Credit Risk Decision Engine - ER Diagram

```mermaid
erDiagram

    DIM_BRANCH ||--o{ FACT_LOANS : identifies
    DIM_DEALER ||--o{ FACT_LOANS : identifies
    DIM_EMPLOYEE ||--o{ FACT_LOANS : identifies
    DIM_MANUFACTURER ||--o{ FACT_LOANS : identifies
    DIM_STATE ||--o{ FACT_LOANS : identifies
    DIM_DATE ||--o{ FACT_LOANS : dates
    DIM_BUREAU_BAND ||--o{ FACT_LOANS : classifies
    FACT_LOANS ||--o{ MODEL_SCORES : receives

    DIM_BRANCH {
        int branch_key PK
        int branch_id UK
    }

    DIM_DEALER {
        int dealer_key PK
        int supplier_id UK
    }

    DIM_EMPLOYEE {
        int employee_key PK
        int employee_code_id UK
    }

    DIM_MANUFACTURER {
        int manufacturer_key PK
        int manufacturer_id UK
    }

    DIM_STATE {
        int state_key PK
        int state_id UK
    }

    DIM_DATE {
        int date_key PK
        text full_date UK
    }

    DIM_BUREAU_BAND {
        int bureau_band_key PK
        text bureau_band UK
    }

    FACT_LOANS {
        int loan_id PK
        int branch_key FK
        int dealer_key FK
        int employee_key FK
        int manufacturer_key FK
        int state_key FK
        int disbursal_date_key FK
        int birth_date_key FK
        int bureau_band_key FK
        real disbursed_amount
        real asset_cost
        real ltv
        int loan_default
        text dataset_split
    }

    MODEL_SCORES {
        int score_id PK
        int loan_id FK
        text model_name
        text model_version
        real predicted_probability
    }

    POLICY_RUNS {
        int policy_run_id PK
        text model_name
        real probability_cutoff
    }

    AUDIT_LOG {
        int audit_id PK
        text table_name
        int record_id
        text operation
    }
```
"""

# Save both files
(docs / "database_architecture.md").write_text(architecture)
(docs / "er_diagram.md").write_text(er_diagram)

print("SUCCESS: Database documentation created.")
print("1. docs/database/database_architecture.md")
print("2. docs/database/er_diagram.md")
