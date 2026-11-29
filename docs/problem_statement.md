# Problem Statement — Credit Risk & Loan Default Decision Engine

## 1. Business context
The project brief describes an Indian NBFC financing two-wheelers and small vehicles through a large dealer network. The stated business concern is that first-EMI defaults are costly and that current approval decisions do not adequately distinguish risky borrowers, while dealer- and branch-level risk is not sufficiently visible.

The analytical target is `loan_default`: whether a borrower missed the first EMI. This is a first-EMI default model, not a lifetime probability-of-default or lifetime-loss model.

## 2. Stakeholders
- **Chief Risk Officer (CRO):** portfolio risk, approval policy and risk-adjusted profitability.
- **Credit committee:** approve / refer / reject policy, cut-offs and pricing guardrails.
- **Collections:** identify expected early-default workload and collection exposure.
- **Sales and dealer-management teams:** monitor dealer and branch sourcing quality and investigate outliers.

## 3. Decisions to support
1. **Application decision:** estimate first-EMI default risk and support approve / refer / reject recommendations.
2. **Pricing:** compare risk grades and evaluate risk-based pricing under explicitly supplied assumptions.
3. **Policy:** simulate approval cut-offs and compare approval rate, bad rate, expected loss and risk-adjusted profit.
4. **Dealer / branch action:** identify statistically unusual risk concentrations while applying minimum-volume and uncertainty controls.

## 4. KPI tree
Applications
  └── Approval rate = approved applications / eligible applications
       └── Bad rate = first-EMI defaults / approved loans (define denominator consistently)
            └── Expected loss = PD × LGD × EAD (assumption-driven; not directly observed lifetime loss)
                 └── Risk-adjusted profit = modelled revenue − funding cost − expected loss − operating / collection costs

The final formula and all monetary assumptions must be documented before policy optimisation. The dataset does not contain the complete cost and revenue inputs; the project brief requires business assumptions to be supplied through a Google Sheet.

## 5. Dataset and target
- Dataset: L&T Vehicle Loan Default Prediction, released for the LTFS Data Science FinHack.
- Source: https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction
- Expected files: `train.csv`, `test.csv`, `data_dictionary.csv`.
- The brief describes approximately 233,000 labelled training loans and approximately 112,000 unlabelled test loans; actual dimensions will be recorded only after download and validation.
- Target: `loan_default` (first-EMI default indicator).

## 6. Assumptions and controls
| Item | Treatment |
|---|---|
| LGD, interest rate, tenure, fees, cost of funds, collection cost | Business-supplied assumptions; do not invent as observed facts |
| Max LTV and target bad rate | Policy inputs; leave unset until justified and approved |
| Two-digit DOB years | Document and test a century rule before transforming |
| Employment type missingness | Profile missingness before deciding treatment |
| Bureau score 0 | Preserve distinction between no bureau history and genuinely low score |
| Outliers | Profile distributions and justify any cap using training data only |
| Test set | Unlabelled; use for batch scoring and drift monitoring, not supervised performance evaluation |
| Validation | Out-of-time split based on disbursal date; prevent temporal leakage |
| Dealer / branch default rates | Compute out-of-fold / historical-only rates; never use validation-period outcomes as features |
| Rejected applicants | Recognise reject-inference limitation; historical data does not include rejected applicants |

## 7. Success criteria
A defensible deliverable will include a validated ingestion and audit pipeline, documented cleaning decisions, a SQLite star schema and required SQL analysis, an interpretable WoE/IV scorecard, a calibrated ML model with out-of-time evaluation, explainability and drift monitoring, an assumption-driven policy simulator, Google Sheets controls, a Streamlit decision app, tests and reproducible documentation.

No performance metric, approval cut-off, financial impact or business recommendation will be reported until it is calculated from the validated data and documented assumptions.
