<!-- HOW TO USE: replace every {{PLACEHOLDER}} with your own value, paste your real outputs
     where it says "PASTE", and delete these comment lines before submitting. -->

# Credit Risk & Loan Default Decision Engine — India Vehicle Loans

> A credit scorecard, a calibrated ML model and a profit-optimised approval policy for
> ~233k real Indian vehicle loans, with a Google Sheets control layer and a live Streamlit app.

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit)]({{APP_URL}})
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![Google Sheets](https://img.shields.io/badge/Google%20Sheets-34A853?logo=googlesheets&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![CI](https://github.com/{{GITHUB_USER}}/indian-credit-risk-decision-engine/actions/workflows/ci.yml/badge.svg)

**Live app:** {{APP_URL}}  |  **Video (7 min):** {{VIDEO_URL}}  |  **Google Sheet (view-only):** {{SHEET_URL}}

---

## Table of Contents
1. [Business Problem](#1-business-problem)
2. [Dataset](#2-dataset)
3. [Tech Stack](#3-tech-stack)
4. [Architecture](#4-architecture)
5. [Dashboard Preview](#5-dashboard-preview)
6. [Data Quality & Cleaning](#6-data-quality--cleaning)
7. [SQL Highlights](#7-sql-highlights)
8. [Results](#8-results)
9. [Key Insights](#9-key-insights)
10. [Recommendations](#10-recommendations)
11. [Limitations](#11-limitations)
12. [How to Run](#12-how-to-run)
13. [Project Structure](#13-project-structure)
14. [What I Learned](#14-what-i-learned)
15. [Author](#15-author)

---

## 1. Business Problem
{{3–4 sentences: who the stakeholder is (Chief Risk Officer / credit committee), what decision this
supports (approve, price, investigate dealers) and why it matters in ₹.}}

**Headline result:** At the recommended cut-off the approval rate is **{{xx}}%**, the bad rate falls
from **{{xx.x}}%** to **{{xx.x}}%**, and risk-adjusted profit improves by **₹{{x.x}} crore** on the
historical portfolio (assumptions from the Policy_Assumptions sheet).

## 2. Dataset
| Item | Detail |
|---|---|
| Source | [L&T Vehicle Loan Default Prediction](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction) |
| Files | `train.csv` ({{rows}} × {{cols}}), `test.csv` ({{rows}} × {{cols}}), `data_dictionary.csv` |
| Period | Disbursals from {{start_date}} to {{end_date}} |
| Target | `loan_default` = 1 if the borrower missed the first EMI (default rate {{xx.x}}%) |
| Known issues | Two-digit birth years, "Xyrs Ymon" text durations, missing employment type, bureau score 0 = no history, extreme balance outliers |

## 3. Tech Stack
| Layer | Tools | Used for |
|---|---|---|
| Language | Python 3.10+, OOP, type hints, logging | Reusable pipeline in `src/` |
| Database | SQLite, SQL (window functions, CTEs, views, trigger) | Star schema + 25+ analytical queries |
| Cloud sheet | Google Sheets API (gspread, google-auth) | Business-controlled assumptions + write-back |
| Wrangling | Pandas, NumPy | Cleaning, 25+ engineered features |
| Statistics | SciPy, Statsmodels | Hypothesis tests, BH correction, bootstrap CIs |
| Modelling | Scikit-learn, LightGBM, Optuna, SHAP | Scorecard, ML model, calibration, reason codes |
| App | Streamlit, Plotly | 8-page live Decision Engine |
| Quality | pytest, ruff, GitHub Actions | {{n}} tests run on every push |

## 4. Architecture
```text
Kaggle CSVs ─► DataLoader ─► DataValidator ─► SQLite star schema (credit_risk.db)
                                                   │
                    Cleaner + FeatureBuilder ◄─────┘
                               │
        ┌──────────────────────┼───────────────────────┐
   WoE/IV Scorecard    LightGBM + Calibration    Monitoring (PSI, dealers)
        └──────────────────────┼───────────────────────┘
                               ▼
Google Sheet (assumptions) ─► PolicyEngine (EL, profit, cut-off) ─► Google Sheet (watchlists, run log)
                               ▼
                 Streamlit Decision Engine (8 pages)
```
![ER diagram](docs/er_diagram.png)

## 5. Dashboard Preview
| Portfolio Overview | Policy Simulator |
|---|---|
| ![](images/app_overview.png) | ![](images/app_policy_simulator.png) |
| **Dealer & Branch Monitor** | **Loan Decision (what-if)** |
| ![](images/app_dealer_monitor.png) | ![](images/app_loan_decision.png) |

## 6. Data Quality & Cleaning
| # | Issue found | Rows affected | Fix applied | Rows after |
|---|---|---|---|---|
| 1 | Two-digit birth years (e.g. "01-01-84") | {{n}} | Century rule: {{your rule}} | {{n}} |
| 2 | "Xyrs Ymon" durations stored as text | {{n}} | Parsed to months | {{n}} |
| 3 | Missing employment type | {{n}} | {{your decision + reason}} | {{n}} |
| 4 | Bureau score 0 / "No Bureau History" | {{n}} | Separate thin-file flag | {{n}} |
| 5 | {{your issue}} | {{n}} | {{fix}} | {{n}} |

Full report: [docs/data_quality_report.md](docs/data_quality_report.md)

## 7. SQL Highlights
- {{25}} queries · {{8}} window functions · {{5}} CTEs · 1 recursive CTE · 3 views · 1 trigger · {{5}} indexes
- Indexing cut `{{query name}}` from {{x}} ms to {{y}} ms (`EXPLAIN QUERY PLAN` in `notebooks/02_sql.ipynb`)

```sql
-- Top 3 riskiest dealers per state (minimum 50 loans)
-- PASTE YOUR QUERY HERE
```

## 8. Results
### 8.1 Hypothesis tests (Benjamini-Hochberg adjusted)
| Hypothesis | Test | Adj. p-value | Effect size | Conclusion |
|---|---|---|---|---|
| Self-employed default more than salaried | Two-proportion z | {{p}} | Cohen's h = {{h}} | {{plain English}} |
| LTV > 85% defaults more | Chi-square | {{p}} | Cramér's V = {{v}} | {{plain English}} |
| {{your hypothesis}} | {{test}} | {{p}} | {{effect}} | {{plain English}} |

### 8.2 Scorecard — top features by Information Value
| Feature | IV | Predictive strength |
|---|---|---|
| {{feature}} | {{0.xx}} | {{weak / medium / strong}} |

### 8.3 Model performance (out-of-time validation)
| Model | ROC-AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Scorecard (WoE + Logistic Regression) | {{}} | {{}} | {{}} | {{}} | {{}} |
| LightGBM (calibrated) | {{}} | {{}} | {{}} | {{}} | {{}} |

![Gains chart](images/gains_chart.png) ![Calibration curve](images/calibration_curve.png)

### 8.4 Credit policy & profit
| Policy | Approval rate | Bad rate | Expected loss (₹) | Risk-adjusted profit (₹) |
|---|---|---|---|---|
| Approve all (current) | 100% | {{xx.x}}% | {{₹ x.x Cr}} | {{₹ x.x Cr}} |
| Recommended cut-off (score {{xxx}}) | {{xx}}% | {{xx.x}}% | {{₹ x.x Cr}} | {{₹ x.x Cr}} |
| Stress test (+25% defaults) | {{xx}}% | {{xx.x}}% | {{₹ x.x Cr}} | {{₹ x.x Cr}} |

![Profit curve](images/profit_curve.png)

### 8.5 Risk-based pricing
| Grade | Score range | Default rate | Share of loans | Suggested rate add-on |
|---|---|---|---|---|
| A | {{}} | {{}} | {{}} | {{}} |

### 8.6 Monitoring (train vs. test)
| Variable | PSI | Status |
|---|---|---|
| Model score | {{0.xx}} | {{stable / watch / drift}} |

## 9. Key Insights
1. {{Insight with a number, e.g. "Loans with LTV above 85% default at x.x% vs y.y% below 75%."}}
2. {{...}}
<!-- 12 insights in total -->

## 10. Recommendations
| # | Action | Est. ₹ impact | Effort | Owner | Risk / trade-off |
|---|---|---|---|---|---|
| 1 | {{action}} | {{₹}} | {{Low/Med/High}} | {{team}} | {{trade-off}} |
<!-- 8 recommendations in total, ordered by priority -->

## 11. Limitations
- Target is **first-EMI default only**, not lifetime loss; true LGD is not in the data.
- Interest rate, LGD and costs are **assumptions** from the Google Sheet, not actuals.
- Only ~3 months of disbursals from one lender: no economic cycle, no seasonality.
- IDs (branch, dealer, state, pincode) are anonymised, so no map or external enrichment.
- Rejected applicants are not in the data (reject-inference problem).
- {{your own limitation}}

## 12. How to Run
```bash
git clone https://github.com/{{GITHUB_USER}}/indian-credit-risk-decision-engine.git
cd indian-credit-risk-decision-engine
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add service-account path + sheet ID
python -m src.data_loader --download                  # downloads the data with kagglehub
make db       # builds the SQLite star schema
make train    # trains scorecard + model, writes models/
make test     # runs pytest
streamlit run app/streamlit_app.py
```
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({{COLAB_URL}})

## 13. Project Structure
```text
PASTE the output of:  tree -L 2 -I ".venv|__pycache__"
```

## 14. What I Learned
- {{The hardest problem and how you solved it}}
- {{One thing you would do differently}}
- {{One skill you can now explain in an interview}}

## 15. Author
**{{Your Name}}** — Data Analyst
[LinkedIn]({{LINKEDIN_URL}}) · [GitHub]({{GITHUB_URL}}) · {{EMAIL}}

*Project brief designed by SK SAHIL for the NYCTA Data Analytics Program (Project 03 / 10).*
