CREATE INDEX IF NOT EXISTS idx_fact_disbursal_date
ON fact_loans(disbursal_date_key);

CREATE INDEX IF NOT EXISTS idx_fact_branch
ON fact_loans(branch_key);

CREATE INDEX IF NOT EXISTS idx_fact_dealer
ON fact_loans(dealer_key);

CREATE INDEX IF NOT EXISTS idx_fact_bureau_band
ON fact_loans(bureau_band_key);

CREATE INDEX IF NOT EXISTS idx_fact_default
ON fact_loans(loan_default);

CREATE INDEX IF NOT EXISTS idx_scores_loan
ON model_scores(loan_id);

CREATE INDEX IF NOT EXISTS idx_policy_run_date
ON policy_runs(run_at);
