
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from validation import out_of_time_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
THRESHOLD = 0.50

ALL_CATEGORICAL = [
    "Employment.Type",
    "PERFORM_CNS.SCORE.DESCRIPTION",
    "branch_id",
    "supplier_id",
    "manufacturer_id",
    "Current_pincode_ID",
    "State_ID",
    "Employee_code_ID",
]

DESCRIPTIVE_CATEGORICAL = [
    "Employment.Type",
    "PERFORM_CNS.SCORE.DESCRIPTION",
]


def evaluate_model(name, model, X_valid, y_valid):
    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    metrics = {
        "model": name,
        "threshold": THRESHOLD,
        "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "pr_auc": float(average_precision_score(y_valid, probabilities)),
        "precision": float(
            precision_score(y_valid, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_valid, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_valid, predictions, zero_division=0)
        ),
    }

    matrix = confusion_matrix(y_valid, predictions)

    pd.DataFrame(
        matrix,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"],
          ).to_csv(REPORTS / f"{name.lower()}_oot_confusion_matrix.csv")

    return metrics


def compare_models():
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

       # Load prepared features and target.
    X = pd.read_csv(PROCESSED / "X_train.csv")
    y = pd.read_csv(PROCESSED / "y_train.csv").squeeze("columns")

    # Load date metadata for chronological validation.
    metadata = pd.read_csv(
        PROCESSED / "train_clean.csv",
        usecols=["disbursal_date", "loan_default"],
    )

    # Verify row alignment.
    if len(metadata) != len(X) or len(y) != len(X):
        raise ValueError(
            "Feature, target, and metadata row counts do not match."
        )

    if not metadata["loan_default"].reset_index(drop=True).equals(
        y.reset_index(drop=True)
    ):
        raise ValueError(
            "Target alignment mismatch between metadata and y."
        )

    # Restore categorical types.
    for column in ALL_CATEGORICAL:
        if column not in X.columns:
            raise ValueError(f"Missing categorical column: {column}")
        X[column] = X[column].astype("string")

    numerical_features = [
        column for column in X.columns
        if column not in ALL_CATEGORICAL
    ]

    # Use the same out-of-time split as Logistic Regression.
    development_idx, validation_idx = out_of_time_split(
        metadata["disbursal_date"]
    )

    X_train = X.iloc[development_idx]
    X_valid = X.iloc[validation_idx]
    y_train = y.iloc[development_idx]
    y_valid = y.iloc[validation_idx]

    print("Dataset shape:", X.shape)
    print("Development rows:", len(X_train))
    print("OOT validation rows:", len(X_valid))
    print("Development default rate:", round(y_train.mean(), 4))
    print("OOT validation default rate:", round(y_valid.mean(), 4))

    results = []

    # --------------------------------------------------
    # Model 1: Random Forest — all 42 features
    # --------------------------------------------------
    rf_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    rf_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=50,
        )),
    ])

    rf_preprocessor = ColumnTransformer([
        ("numeric", rf_numeric, numerical_features),
        ("categorical", rf_categorical, ALL_CATEGORICAL),
    ])

    random_forest = Pipeline([
        ("preprocessor", rf_preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=30,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=RANDOM_STATE,
        )),
    ])

    print("\nTraining Random Forest...")
    random_forest.fit(X_train, y_train)

    rf_metrics = evaluate_model(
        "Random_Forest", random_forest, X_valid, y_valid
    )
    results.append(rf_metrics)

    joblib.dump(
        random_forest,
        MODELS / "random_forest_oot.joblib",
    )

    print("Random Forest completed.")

    # --------------------------------------------------
    # Model 2: HistGradientBoosting
    # Uses numerical + descriptive categorical features.
    # High-cardinality IDs are excluded from this model.
    # --------------------------------------------------
    hgb_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    hgb_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=50,
            sparse_output=False,
        )),
    ])

    hgb_preprocessor = ColumnTransformer([
        ("numeric", hgb_numeric, numerical_features),
        ("categorical", hgb_categorical, DESCRIPTIVE_CATEGORICAL),
    ])

    gradient_boosting = Pipeline([
        ("preprocessor", hgb_preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )),
    ])

    hgb_columns = numerical_features + DESCRIPTIVE_CATEGORICAL

    print("\nTraining HistGradientBoosting...")
    gradient_boosting.fit(
        X_train[hgb_columns],
        y_train,
    )

    hgb_metrics = evaluate_model(
        "HistGradientBoosting",
        gradient_boosting,
        X_valid[hgb_columns],
        y_valid,
    )
    results.append(hgb_metrics)

    joblib.dump(
        gradient_boosting,
        MODELS / "hist_gradient_boosting_oot.joblib",
    )

    print("HistGradientBoosting completed.")

    # --------------------------------------------------
    # Save comparison results
    # --------------------------------------------------
    comparison = pd.DataFrame(results)

    comparison.to_csv(
        REPORTS / "model_comparison_oot.csv",
        index=False,
    )

    with open(
        REPORTS / "model_comparison_oot.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=2)

    print("\nMODEL COMPARISON RESULTS")
    print(comparison.to_string(index=False))
    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    compare_models()
