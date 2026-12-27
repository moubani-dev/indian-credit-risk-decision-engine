PRAGMA foreign_keys = ON;

-- 1. Dimension tables

CREATE TABLE IF NOT EXISTS dim_branch (
    branch_key INTEGER PRIMARY KEY,
    branch_id INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_dealer (
    dealer_key INTEGER PRIMARY KEY,
    supplier_id INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_employee (
    employee_key INTEGER PRIMARY KEY,
    employee_code_id INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_manufacturer (
    manufacturer_key INTEGER PRIMARY KEY,
    manufacturer_id INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_state (
    state_key INTEGER PRIMARY KEY,
    state_id INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date TEXT NOT NULL UNIQUE,
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    month_name TEXT NOT NULL,
    week INTEGER NOT NULL,
    day INTEGER NOT NULL,
    day_name TEXT NOT NULL,
    is_weekend INTEGER NOT NULL CHECK (is_weekend IN (0, 1))
);

CREATE TABLE IF NOT EXISTS dim_bureau_band (
    bureau_band_key INTEGER PRIMARY KEY,
    bureau_band TEXT NOT NULL UNIQUE,
    min_score INTEGER,
    max_score INTEGER,
    description TEXT
);

-- 2. Central loan fact table

CREATE TABLE IF NOT EXISTS fact_loans (
    loan_id INTEGER PRIMARY KEY,

    branch_key INTEGER NOT NULL,
    dealer_key INTEGER NOT NULL,
    employee_key INTEGER NOT NULL,
    manufacturer_key INTEGER NOT NULL,
    state_key INTEGER NOT NULL,
    disbursal_date_key INTEGER NOT NULL,
    birth_date_key INTEGER,
    bureau_band_key INTEGER NOT NULL,

    disbursed_amount REAL NOT NULL CHECK (disbursed_amount >= 0),
    asset_cost REAL NOT NULL CHECK (asset_cost > 0),
    ltv REAL NOT NULL CHECK (ltv BETWEEN 0 AND 100),

    employment_type TEXT,
    perform_cns_score INTEGER NOT NULL,

    mobile_no_avl_flag INTEGER NOT NULL CHECK (mobile_no_avl_flag IN (0, 1)),
    aadhar_flag INTEGER NOT NULL CHECK (aadhar_flag IN (0, 1)),
    pan_flag INTEGER NOT NULL CHECK (pan_flag IN (0, 1)),
    voter_id_flag INTEGER NOT NULL CHECK (voter_id_flag IN (0, 1)),
    driving_flag INTEGER NOT NULL CHECK (driving_flag IN (0, 1)),
    passport_flag INTEGER NOT NULL CHECK (passport_flag IN (0, 1)),

    pri_no_of_accts INTEGER,
    pri_active_accts INTEGER,
    pri_overdue_accts INTEGER,
    pri_current_balance REAL,
    pri_sanctioned_amount REAL,
    pri_disbursed_amount REAL,

    sec_no_of_accts INTEGER,
    sec_active_accts INTEGER,
    sec_overdue_accts INTEGER,
    sec_current_balance REAL,
    sec_sanctioned_amount REAL,
    sec_disbursed_amount REAL,

    primary_instal_amt REAL,
    sec_instal_amt REAL,

    new_accts_in_last_six_months INTEGER,
    delinquent_accts_in_last_six_months INTEGER,
    average_acct_age_months INTEGER,
    credit_history_length_months INTEGER,
    no_of_inquiries INTEGER,

    loan_default INTEGER CHECK (loan_default IN (0, 1)),
    dataset_split TEXT NOT NULL CHECK (dataset_split IN ('train', 'test')),

    FOREIGN KEY (branch_key) REFERENCES dim_branch(branch_key),
    FOREIGN KEY (dealer_key) REFERENCES dim_dealer(dealer_key),
    FOREIGN KEY (employee_key) REFERENCES dim_employee(employee_key),
    FOREIGN KEY (manufacturer_key) REFERENCES dim_manufacturer(manufacturer_key),
    FOREIGN KEY (state_key) REFERENCES dim_state(state_key),
    FOREIGN KEY (disbursal_date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (birth_date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (bureau_band_key) REFERENCES dim_bureau_band(bureau_band_key)
);

-- 3. Model scoring history

CREATE TABLE IF NOT EXISTS model_scores (
    score_id INTEGER PRIMARY KEY AUTOINCREMENT,
    loan_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_probability REAL NOT NULL
        CHECK (predicted_probability BETWEEN 0 AND 1),
    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    scored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (loan_id) REFERENCES fact_loans(loan_id)
);

-- 4. Policy simulation history

CREATE TABLE IF NOT EXISTS policy_runs (
    policy_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    probability_cutoff REAL NOT NULL
        CHECK (probability_cutoff BETWEEN 0 AND 1),
    approval_rate REAL,
    bad_rate REAL,
    expected_loss REAL,
    interest_income REAL,
    risk_adjusted_profit REAL,
    assumptions_json TEXT,
    run_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 5. Audit history

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    record_id INTEGER NOT NULL,
    operation TEXT NOT NULL,
    old_values TEXT,
    new_values TEXT,
    changed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
