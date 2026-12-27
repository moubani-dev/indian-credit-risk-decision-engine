-- Indian Credit Risk Decision Engine
-- Phase 03: Advanced SQL Analytics
-- SQLite

-- =========================================================
-- THREE REUSABLE VIEWS
-- =========================================================

CREATE VIEW IF NOT EXISTS vw_loan_portfolio AS
SELECT
    f.loan_id,
    f.dataset_split,
    f.disbursed_amount,
    f.asset_cost,
    f.ltv,
    f.perform_cns_score,
    b.bureau_band,
    d.full_date AS disbursal_date,
    s.state_id,
    br.branch_id,
    de.supplier_id,
    f.loan_default
FROM fact_loans f
JOIN dim_bureau_band b ON f.bureau_band_key = b.bureau_band_key
JOIN dim_date d ON f.disbursal_date_key = d.date_key
JOIN dim_state s ON f.state_key = s.state_key
JOIN dim_branch br ON f.branch_key = br.branch_key
JOIN dim_dealer de ON f.dealer_key = de.dealer_key;

CREATE VIEW IF NOT EXISTS vw_train_default_summary AS
SELECT
    COUNT(*) AS total_loans,
    SUM(loan_default) AS total_defaults,
    ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct,
    ROUND(AVG(disbursed_amount), 2) AS average_disbursed_amount,
    ROUND(AVG(ltv), 2) AS average_ltv
FROM fact_loans
WHERE dataset_split = 'train';

CREATE VIEW IF NOT EXISTS vw_dealer_risk AS
SELECT
    de.supplier_id,
    COUNT(*) AS loan_count,
    SUM(f.loan_default) AS defaults,
    ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct,
    ROUND(AVG(f.ltv), 2) AS average_ltv
FROM fact_loans f
JOIN dim_dealer de ON f.dealer_key = de.dealer_key
WHERE f.dataset_split = 'train'
GROUP BY de.supplier_id;

-- =========================================================
-- 25 ANALYTICAL QUERIES
-- =========================================================

-- Q01. Overall training portfolio performance
SELECT COUNT(*) AS loans,
       SUM(loan_default) AS defaults,
       ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans
WHERE dataset_split = 'train';

-- Q02. Daily disbursals and defaults
SELECT d.full_date,
       COUNT(*) AS loans,
       SUM(f.disbursed_amount) AS disbursed_value,
       SUM(f.loan_default) AS defaults,
       ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans f
JOIN dim_date d ON f.disbursal_date_key = d.date_key
WHERE f.dataset_split = 'train'
GROUP BY d.full_date
ORDER BY d.full_date;

-- Q03. Seven-day moving average of daily default rate
WITH daily AS (
    SELECT d.full_date,
           AVG(f.loan_default) AS daily_default_rate
    FROM fact_loans f
    JOIN dim_date d ON f.disbursal_date_key = d.date_key
    WHERE f.dataset_split = 'train'
    GROUP BY d.full_date
)
SELECT full_date,
       ROUND(daily_default_rate * 100, 2) AS daily_rate_pct,
       ROUND(
           AVG(daily_default_rate) OVER (
               ORDER BY full_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
           ) * 100, 2
       ) AS seven_day_average_pct
FROM daily
ORDER BY full_date;

-- Q04. Default rate by bureau band
SELECT b.bureau_band, COUNT(*) AS loans,
       SUM(f.loan_default) AS defaults,
       ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans f
JOIN dim_bureau_band b ON f.bureau_band_key = b.bureau_band_key
WHERE f.dataset_split = 'train'
GROUP BY b.bureau_band
ORDER BY default_rate_pct DESC;

-- Q05. Default rate by LTV band
SELECT
    CASE
        WHEN ltv < 70 THEN 'Below 70%'
        WHEN ltv < 80 THEN '70-79.99%'
        WHEN ltv < 90 THEN '80-89.99%'
        ELSE '90% and above'
    END AS ltv_band,
    COUNT(*) AS loans,
    ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans
WHERE dataset_split = 'train'
GROUP BY ltv_band
ORDER BY default_rate_pct DESC;

-- Q06. Default rate by employment type
SELECT COALESCE(employment_type, 'Unknown') AS employment_type,
       COUNT(*) AS loans,
       ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans
WHERE dataset_split = 'train'
GROUP BY employment_type
ORDER BY default_rate_pct DESC;


-- Q07. Default rate by age band
WITH loan_age AS (
    SELECT
        f.loan_id,
        f.loan_default,
        CAST(
            (julianday(d.full_date) - julianday(b.full_date)) / 365.2425
            AS INTEGER
        ) AS age_at_disbursal
    FROM fact_loans f
    JOIN dim_date d
        ON f.disbursal_date_key = d.date_key
    LEFT JOIN dim_date b
        ON f.birth_date_key = b.date_key
    WHERE f.dataset_split = 'train'
)
SELECT
    CASE
        WHEN age_at_disbursal IS NULL THEN 'Unknown'
        WHEN age_at_disbursal < 25 THEN 'Under 25'
        WHEN age_at_disbursal < 35 THEN '25-34'
        WHEN age_at_disbursal < 45 THEN '35-44'
        WHEN age_at_disbursal < 55 THEN '45-54'
        ELSE '55+'
    END AS age_band,
    COUNT(*) AS loan_count,
    SUM(loan_default) AS defaults,
    ROUND(100.0 * SUM(loan_default) / COUNT(*), 2) AS default_rate_pct
FROM loan_age
GROUP BY age_band
ORDER BY
    CASE age_band
        WHEN 'Under 25' THEN 1
        WHEN '25-34' THEN 2
        WHEN '35-44' THEN 3
        WHEN '45-54' THEN 4
        WHEN '55+' THEN 5
        ELSE 6
    END;


-- Q08. Default rate by state
SELECT s.state_id, COUNT(*) AS loans,
       ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans f
JOIN dim_state s ON f.state_key = s.state_key
WHERE f.dataset_split = 'train'
GROUP BY s.state_id
ORDER BY default_rate_pct DESC;

-- Q09. Top 3 riskiest dealers per state, minimum 30 loans
WITH dealer_risk AS (
    SELECT s.state_id, de.supplier_id,
           COUNT(*) AS loans,
           AVG(f.loan_default) AS bad_rate
    FROM fact_loans f
    JOIN dim_state s ON f.state_key = s.state_key
    JOIN dim_dealer de ON f.dealer_key = de.dealer_key
    WHERE f.dataset_split = 'train'
    GROUP BY s.state_id, de.supplier_id
    HAVING COUNT(*) >= 30
),
ranked AS (
    SELECT *,
           RANK() OVER (
               PARTITION BY state_id ORDER BY bad_rate DESC
           ) AS risk_rank
    FROM dealer_risk
)
SELECT state_id, supplier_id, loans,
       ROUND(bad_rate * 100, 2) AS default_rate_pct, risk_rank
FROM ranked
WHERE risk_rank <= 3
ORDER BY state_id, risk_rank;

-- Q10. Branch ranking by default rate
WITH branch_stats AS (
    SELECT br.branch_id, COUNT(*) AS loans,
           AVG(f.loan_default) AS bad_rate
    FROM fact_loans f
    JOIN dim_branch br ON f.branch_key = br.branch_key
    WHERE f.dataset_split = 'train'
    GROUP BY br.branch_id
)
SELECT *,
       RANK() OVER (ORDER BY bad_rate DESC) AS risk_rank
FROM branch_stats;

-- Q11. Dealer ranking within each state
WITH dealer_stats AS (
    SELECT s.state_id, de.supplier_id,
           COUNT(*) AS loans, AVG(f.loan_default) AS bad_rate
    FROM fact_loans f
    JOIN dim_state s ON f.state_key = s.state_key
    JOIN dim_dealer de ON f.dealer_key = de.dealer_key
    WHERE f.dataset_split = 'train'
    GROUP BY s.state_id, de.supplier_id
)
SELECT *,
       DENSE_RANK() OVER (
           PARTITION BY state_id ORDER BY bad_rate DESC
       ) AS dealer_rank
FROM dealer_stats;

-- Q12. Loan risk deciles using NTILE
SELECT loan_id, loan_default,
       NTILE(10) OVER (ORDER BY ltv DESC) AS ltv_decile
FROM fact_loans
WHERE dataset_split = 'train';

-- Q13. Default rate by LTV decile
WITH deciles AS (
    SELECT loan_default,
           NTILE(10) OVER (ORDER BY ltv) AS decile
    FROM fact_loans
    WHERE dataset_split = 'train'
)
SELECT decile, COUNT(*) AS loans,
       ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct
FROM deciles
GROUP BY decile
ORDER BY decile;

-- Q14. Running total of monthly disbursals
WITH monthly AS (
    SELECT substr(d.full_date, 1, 7) AS month,
           SUM(f.disbursed_amount) AS disbursed
    FROM fact_loans f
    JOIN dim_date d ON f.disbursal_date_key = d.date_key
    WHERE f.dataset_split = 'train'
    GROUP BY substr(d.full_date, 1, 7)
)
SELECT month, disbursed,
       SUM(disbursed) OVER (ORDER BY month) AS running_disbursals
FROM monthly;

-- Q15. Month-over-month disbursal change using LAG
WITH monthly AS (
    SELECT substr(d.full_date, 1, 7) AS month,
           SUM(f.disbursed_amount) AS disbursed
    FROM fact_loans f
    JOIN dim_date d ON f.disbursal_date_key = d.date_key
    WHERE f.dataset_split = 'train'
    GROUP BY substr(d.full_date, 1, 7)
)
SELECT month, disbursed,
       LAG(disbursed) OVER (ORDER BY month) AS previous_month,
       disbursed - LAG(disbursed) OVER (ORDER BY month) AS change
FROM monthly;

-- Q16. Next month's portfolio value using LEAD
WITH monthly AS (
    SELECT substr(d.full_date, 1, 7) AS month,
           SUM(f.disbursed_amount) AS disbursed
    FROM fact_loans f
    JOIN dim_date d ON f.disbursal_date_key = d.date_key
    WHERE f.dataset_split = 'train'
    GROUP BY substr(d.full_date, 1, 7)
)
SELECT month, disbursed,
       LEAD(disbursed) OVER (ORDER BY month) AS next_month_disbursals
FROM monthly;

-- Q17. Percentile ranking of bureau scores
SELECT loan_id, perform_cns_score,
       PERCENT_RANK() OVER (ORDER BY perform_cns_score) AS percentile_rank
FROM fact_loans
WHERE dataset_split = 'train';

-- Q18. Average LTV by branch with branch ranking
WITH branch_ltv AS (
    SELECT br.branch_id, AVG(f.ltv) AS average_ltv
    FROM fact_loans f
    JOIN dim_branch br ON f.branch_key = br.branch_key
    WHERE f.dataset_split = 'train'
    GROUP BY br.branch_id
)
SELECT *,
       DENSE_RANK() OVER (ORDER BY average_ltv DESC) AS ltv_rank
FROM branch_ltv;

-- Q19. High-risk loans by bureau and LTV
SELECT b.bureau_band, COUNT(*) AS loans,
       ROUND(AVG(f.loan_default) * 100, 2) AS bad_rate,
       ROUND(AVG(f.ltv), 2) AS average_ltv
FROM fact_loans f
JOIN dim_bureau_band b ON f.bureau_band_key = b.bureau_band_key
WHERE f.dataset_split = 'train'
GROUP BY b.bureau_band
HAVING COUNT(*) >= 100;


-- Q20. Weekly loan vintage performance
SELECT
    strftime('%Y-W%W', d.full_date) AS vintage_week,
    COUNT(*) AS loan_count,
    SUM(f.loan_default) AS defaults,
    ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct,
    ROUND(SUM(f.disbursed_amount), 2) AS total_disbursed
FROM fact_loans f
JOIN dim_date d
    ON f.disbursal_date_key = d.date_key
WHERE f.dataset_split = 'train'
GROUP BY vintage_week
ORDER BY vintage_week;


-- Q21. Cumulative bad capture by LTV decile
WITH scored AS (
    SELECT loan_default,
           NTILE(10) OVER (ORDER BY ltv DESC) AS decile
    FROM fact_loans
    WHERE dataset_split = 'train'
),
summary AS (
    SELECT decile, COUNT(*) AS loans,
           SUM(loan_default) AS defaults
    FROM scored
    GROUP BY decile
)
SELECT decile, loans, defaults,
       SUM(defaults) OVER (ORDER BY decile) AS cumulative_defaults,
       ROUND(
           100.0 * SUM(defaults) OVER (ORDER BY decile) /
           NULLIF((SELECT SUM(loan_default) FROM fact_loans
                   WHERE dataset_split = 'train'), 0), 2
       ) AS cumulative_bad_capture_pct
FROM summary
ORDER BY decile;

-- Q22. Dealer risk percentile
SELECT supplier_id, loan_count, default_rate_pct,
       PERCENT_RANK() OVER (ORDER BY default_rate_pct) AS risk_percentile
FROM vw_dealer_risk
WHERE loan_count >= 30;


-- Q23. Branch ranking changes week over week
WITH weekly_branch AS (
    SELECT
        strftime('%Y-W%W', d.full_date) AS vintage_week,
        f.branch_key,
        COUNT(*) AS loan_count,
        SUM(f.loan_default) AS defaults,
        ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct
    FROM fact_loans f
    JOIN dim_date d
        ON f.disbursal_date_key = d.date_key
    WHERE f.dataset_split = 'train'
    GROUP BY vintage_week, f.branch_key
),
ranked_branch AS (
    SELECT
        vintage_week,
        branch_key,
        loan_count,
        defaults,
        default_rate_pct,
        RANK() OVER (
            PARTITION BY vintage_week
            ORDER BY default_rate_pct DESC
        ) AS weekly_rank
    FROM weekly_branch
    WHERE loan_count >= 10
),
rank_changes AS (
    SELECT
        *,
        LAG(weekly_rank) OVER (
            PARTITION BY branch_key
            ORDER BY vintage_week
        ) AS previous_week_rank
    FROM ranked_branch
)
SELECT
    vintage_week,
    branch_key,
    loan_count,
    default_rate_pct,
    weekly_rank,
    previous_week_rank,
    previous_week_rank - weekly_rank AS rank_improvement
FROM rank_changes
ORDER BY vintage_week, weekly_rank;


-- Q24. Recursive calendar spine for daily portfolio reporting
WITH RECURSIVE calendar(day) AS (
    SELECT MIN(full_date)
    FROM dim_date
    WHERE full_date IN (
        SELECT d.full_date
        FROM fact_loans f
        JOIN dim_date d ON f.disbursal_date_key = d.date_key
        WHERE f.dataset_split = 'train'
    )
    UNION ALL
    SELECT date(day, '+1 day')
    FROM calendar
    WHERE day < (
        SELECT MAX(d.full_date)
        FROM fact_loans f
        JOIN dim_date d ON f.disbursal_date_key = d.date_key
        WHERE f.dataset_split = 'train'
    )
)
SELECT c.day, COUNT(f.loan_id) AS loans,
       COALESCE(SUM(f.disbursed_amount), 0) AS disbursed
FROM calendar c
LEFT JOIN dim_date d ON d.full_date = c.day
LEFT JOIN fact_loans f
    ON f.disbursal_date_key = d.date_key
   AND f.dataset_split = 'train'
GROUP BY c.day
ORDER BY c.day;

-- Q25. Risk summary by manufacturer
SELECT m.manufacturer_id, COUNT(*) AS loans,
       SUM(f.loan_default) AS defaults,
       ROUND(AVG(f.loan_default) * 100, 2) AS default_rate_pct
FROM fact_loans f
JOIN dim_manufacturer m
  ON f.manufacturer_key = m.manufacturer_key
WHERE f.dataset_split = 'train'
GROUP BY m.manufacturer_id
ORDER BY default_rate_pct DESC;
