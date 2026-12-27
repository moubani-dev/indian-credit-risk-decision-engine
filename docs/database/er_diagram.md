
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
