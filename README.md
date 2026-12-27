# Indian Credit Risk Decision Engine

**A data analytics and machine learning project for predicting first-EMI loan defaults in the Indian vehicle finance sector.**

[![Python](https://img.shields.io/badge/Python-3.15-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-3.1.2-150458?logo=pandas)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9.1-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Project-In%20Progress-yellow)]()

**GitHub Repository:** https://github.com/moubani-dev/indian-credit-risk-decision-engine

---

## Table of Contents

1. Business Problem
2. Dataset
3. Tech Stack
4. Architecture
5. Dashboard Preview
6. Data Quality & Cleaning
7. SQL Highlights
8. Results
9. Key Insights
10. Recommendations
11. Limitations
12. How to Run
13. Project Structure
14. What I Learned
15. Author

---

## 1. Business Problem

Vehicle financing companies face the challenge of identifying borrowers who may fail to repay their loans. Early loan defaults can cause financial losses and increase collection costs.

The objective of this project is to develop a Credit Risk Decision Engine that analyses historical vehicle loan data and predicts the possibility of first-EMI default.

The project currently focuses on data preparation, feature engineering, chronological model validation and machine learning model comparison.

The long-term objective is to support better credit decisions, risk assessment and loan portfolio monitoring.

**Current project status:** Data preparation and initial machine learning evaluation completed. The remaining decision-engine components are under development.

## 2. Dataset

The project uses the L&T Vehicle Loan Default Prediction dataset.

| Item | Details |
|---|---|
| Dataset | L&T Vehicle Loan Default Prediction |
| Source | [Kaggle Dataset](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction) |
| Training data | 233,154 rows |
| Testing data | 112,392 rows |
| Training columns | 41 |
| Testing columns | 40 |
| Data period | August 2018 – October 2018 |
| Target variable | `loan_default` |
| Default class | 1 |
| Non-default class | 0 |

### Target Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Non-default (0) | 182,543 | 78.29% |
| Default (1) | 50,611 | 21.71% |

The target variable represents whether a borrower defaulted on the first EMI.

## 3. Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| SQLite | Planned database and SQL analysis |
| Git | Version control |
| GitHub | Source code management |
| VS Code | Development environment |

### Machine Learning Models

- Logistic Regression
- Random Forest Classifier
- HistGradientBoosting Classifier

## 4. Architecture

### Current Implemented Workflow

```text
              Raw CSV Datasets
                     |
                     v
              Data Preparation
                     |
                     v
              Data Cleaning
                     |
                     v
             Feature Engineering
                     |
                     v
             Processed Features
                     |
                     v
          Chronological Validation
                     |
          +----------+----------+
          |          |          |
          v          v          v
      Logistic    Random     Histogram
     Regression   Forest    Gradient Boosting
          |          |          |
          +----------+----------+
                     |
                     v
              Model Evaluation
                     |
                     v
             Performance Reports
```

### Planned Architecture

The next development stages will extend the workflow with:

- SQLite database and star schema
- Statistical analysis and credit scorecard
- Probability calibration and explainability
- Credit policy and profit optimisation
- Google Sheets integration
- Streamlit decision dashboard
- Portfolio and dealer monitoring

## 5. Dashboard Preview

**Status: In Progress**

The Streamlit dashboard has not yet been implemented.

Planned dashboard components:

- Portfolio Overview
- Credit Risk Analysis
- Model Performance
- Loan Default Prediction
- Policy Simulator
- Dealer and Branch Monitoring

Screenshots and the application link will be added after implementation.

## 6. Data Quality & Cleaning

Data preparation was performed before model development.

### Data Quality Checks

| Check | Result |
|---|---|
| Duplicate training records | None found |
| Duplicate loan IDs | None found |
| Train-test ID overlap | None found |
| Missing employment type | Identified |
| Negative primary balance | 448 training records |
| Negative secondary balance | 61 training records |
| Delinquent accounts exceeding primary accounts | 127 training records |

### Cleaning Operations

- Standardised column names.
- Parsed date and employment-duration fields.
- Converted employment duration into months.
- Handled missing employment types using an Unknown category.
- Created flags for negative account balances.
- Identified unusual delinquency records.
- Calculated borrower age at loan disbursal.
- Removed selected raw and non-predictive fields during feature preparation.

Unusual financial values were preserved and flagged rather than automatically deleted.

### Feature Engineering

The feature preparation pipeline creates model-ready numerical and categorical variables.

Training and testing feature columns are checked for consistency before model development.

## 7. SQL Highlights

**Status: Planned**

The SQLite database and advanced SQL analysis are upcoming project phases.

Planned work includes:

- Database schema design
- Fact and dimension tables
- Primary and foreign keys
- SQL joins and aggregations
- Common Table Expressions (CTEs)
- Window functions
- Views and indexes
- Query performance analysis

SQL results will be added after implementation and validation.

## 8. Results

### 8.1 Out-of-Time Validation Strategy

A chronological validation approach was used to evaluate model performance on later data.

| Dataset | Period | Records | Purpose |
|---|---|---:|---|
| Development | August–September 2018 | 134,790 | Model training |
| Validation | October 2018 | 98,364 | Out-of-time evaluation |

October data was kept separate from model training and threshold selection.

### 8.2 Logistic Regression Performance

**October 2018 out-of-time validation**

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6492 |
| PR-AUC | 0.3493 |
| Precision | 0.3563 |
| Recall | 0.4220 |
| F1-score | 0.3864 |

Classification threshold: 0.50

### 8.3 Model Comparison

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6492 | 0.3493 | 0.3563 | 0.4220 | 0.3864 |
| Random Forest | 0.6234 | 0.3257 | 0.3057 | 0.5705 | 0.3981 |
| HistGradientBoosting | 0.6293 | 0.3300 | 0.5809 | 0.0034 | 0.0068 |

The models show different performance characteristics.

Logistic Regression achieved the highest ROC-AUC and PR-AUC. Random Forest achieved higher recall and F1-score at the 0.50 threshold. HistGradientBoosting identified very few defaults at that threshold.

No final production model has been selected.

### 8.4 Threshold Analysis

Threshold selection was explored using August 2018 for training and September 2018 for threshold evaluation.

| Model | Tested Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 0.2689 | 0.6450 | 0.3796 |
| Random Forest | 0.50 | 0.2572 | 0.6306 | 0.3653 |
| HistGradientBoosting | 0.20 | 0.2458 | 0.7368 | 0.3687 |

October was not used for threshold selection.

The final business threshold will require further evaluation using credit risk costs and profitability assumptions.

### 8.5 Calibration Analysis

**Status: In Progress**

Probability calibration will be evaluated using:

- Brier Score
- Log Loss
- Calibration Curves

### 8.6 Further Model Evaluation

The following analyses are planned:

- Gini coefficient
- KS statistic
- Gains and lift analysis
- Feature importance
- Permutation importance
- Model explainability
- Fairness analysis

## 9. Key Insights

Current findings:

1. The training dataset contains 233,154 loan records.
2. The default class represents approximately 21.71% of training records.
3. The dataset has an imbalanced target distribution.
4. October's observed default rate was approximately 23.51%.
5. The development-period default rate was approximately 20.39%.
6. The October default rate was higher than the development-period rate.
7. Logistic Regression achieved the highest ROC-AUC among the three evaluated models.
8. Random Forest achieved the highest recall at the 0.50 threshold.
9. HistGradientBoosting requires further threshold and calibration investigation.
10. Chronological validation provides a more realistic evaluation than relying only on random splitting.
11. Missing employment information and unusual account balances require careful treatment.
12. Model thresholds should consider business costs rather than F1-score alone.

Further statistical and business insights will be added after the remaining analysis phases.

## 10. Recommendations

The following are planned recommendations, subject to further validation:

1. Investigate the change in default rates across disbursal periods.
2. Evaluate model thresholds based on the cost of missed defaults and rejected good borrowers.
3. Perform probability calibration before interpreting model scores as reliable default probabilities.
4. Analyse important borrower and loan characteristics.
5. Monitor unusual financial and delinquency records.
6. Compare model performance across borrower and loan segments.
7. Develop dealer and branch risk monitoring.
8. Build a profitability-based credit policy simulator.

Financial impact estimates, implementation effort, owners and trade-offs will be added after the policy analysis.

## 11. Limitations

- The target represents first-EMI default, not lifetime loan default.
- The dataset covers a relatively short period.
- The dataset does not directly provide all information needed to calculate actual Loss Given Default (LGD).
- Interest rates, collection costs and cost of funds require external assumptions.
- The test dataset does not contain target labels.
- The model comparison is based on a limited set of algorithms.
- The current evaluation does not establish production readiness.
- Calibration and fairness analysis are still pending.
- Rejected applicants are not represented in the available historical data.

## 12. How to Run

### Clone the Repository

```bash
git clone https://github.com/moubani-dev/indian-credit-risk-decision-engine.git
```

### Navigate to the Project

```bash
cd indian-credit-risk-decision-engine
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dataset Setup

Download the dataset from Kaggle and place the following files inside `data/raw/`:

```text
train.csv
test.csv
data_dictionary.csv
```

### Run Data Preparation

```bash
python src/prepare_data.py
```

### Run Feature Engineering

```bash
python src/build_features.py
```

### Train the Baseline Model

```bash
python src/train_baseline.py
```

### Compare Machine Learning Models

```bash
python src/compare_models.py
```

### Analyse Classification Thresholds

```bash
python src/analyze_thresholds.py
```

**Note:** Calibration and additional analysis scripts are under development. Run them only after their current implementation and requirements have been verified.

## 13. Project Structure

```text
indian-credit-risk-decision-engine/
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── problem_statement.md
│   └── phase_tracker.md
│
├── models/
│
├── reports/
│   ├── baseline_oot_metrics.json
│   ├── baseline_oot_confusion_matrix.csv
│   ├── baseline_oot_classification_report.json
│   ├── model_comparison_oot.csv
│   ├── model_comparison_oot.json
│   └── threshold_analysis_aug_sep.csv
│
├── src/
│   ├── prepare_data.py
│   ├── build_features.py
│   ├── validation.py
│   ├── train_baseline.py
│   ├── compare_models.py
│   ├── analyze_thresholds.py
│   ├── analyze_calibration.py
│   ├── analyze_feature_importance.py
│   ├── analyze_permutation_importance.py
│   └── plot_calibration_curves.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

Raw datasets, processed datasets, model binaries and virtual environment files are excluded from Git tracking.

## 14. What I Learned

- Preparing real-world financial datasets for machine learning.
- Performing data quality checks and handling missing values.
- Engineering features from borrower and loan information.
- Building machine learning pipelines using Scikit-learn.
- Comparing multiple classification algorithms.
- Understanding precision, recall, F1-score, ROC-AUC and PR-AUC.
- Applying chronological validation to avoid using future data during training.
- Understanding the importance of threshold selection in imbalanced classification.
- Managing project versions and maintaining a GitHub repository.

## 15. Author

**Moubani Das**

Aspiring Data Analyst | Electronics & Telecommunication Engineering Student

- GitHub: https://github.com/moubani-dev
- Project Repository: https://github.com/moubani-dev/indian-credit-risk-decision-engine

---

**Project Status:** Active Development

This project is being developed in phases, with a focus on reliable data preparation, chronological validation, model evaluation and practical credit risk decision-making.
