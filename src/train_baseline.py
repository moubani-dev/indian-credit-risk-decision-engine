
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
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


def train_baseline():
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

    # Verify row alignment before splitting.
    if len(metadata) != len(X) or len(y) != len(X):
        raise ValueError("Feature, target, and metadata row counts do not match.")

    if not metadata["loan_default"].reset_index(drop=True).equals(
        y.reset_index(drop=True)
    ):
        raise ValueError("Target alignment mismatch between metadata and y.")

        # Explicitly preserve categorical identifiers.
    categorical_features = [
        "Employment.Type",
        "PERFORM_CNS.SCORE.DESCRIPTION",
        "branch_id",
        "supplier_id",
        "manufacturer_id",
        "Current_pincode_ID",
        "State_ID",
        "Employee_code_ID",
    ]

    # Validate that all expected categorical columns exist.
    missing_categories = [
        col for col in categorical_features if col not in X.columns
    ]
    if missing_categories:
        raise ValueError(
            f"Missing categorical columns: {missing_categories}"
        )

    # Restore categorical types after CSV loading.
    for column in categorical_features:
        X[column] = X[column].astype("string")

    numerical_features = [
        column for column in X.columns
        if column not in categorical_features
    ]

    print("Dataset shape:", X.shape)
    print("Numerical features:", len(numerical_features))
    print("Categorical features:", len(categorical_features))

        # Chronological out-of-time split.
    development_idx, validation_idx = out_of_time_split(
        metadata["disbursal_date"]
    )

    X_train = X.iloc[development_idx]
    X_valid = X.iloc[validation_idx]
    y_train = y.iloc[development_idx]
    y_valid = y.iloc[validation_idx]

    print("Development rows:", len(X_train))
    print("OOT validation rows:", len(X_valid))

    # Numerical preprocessing.
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical preprocessing.
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=50,
            ),
        ),
    ])

    # Combine preprocessing.
    preprocessor = ColumnTransformer([
        ("numeric", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    # Baseline classifier.
    model = Pipeline([
        ("preprocessor", preprocessor),
         (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                solver="saga",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                tol=1e-3,
            ),
        ),
    ])

    print("\nTraining Logistic Regression baseline...")
    model.fit(X_train, y_train)

    # Validation predictions.
    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    # Evaluation metrics.
    metrics = {
        "model": "Logistic Regression",
        "validation_rows": int(len(y_valid)),
        "threshold": THRESHOLD,
        "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "pr_auc": float(average_precision_score(y_valid, probabilities)),
        "precision": float(precision_score(
            y_valid, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_valid, predictions, zero_division=0
        )),
        "f1_score": float(f1_score(
            y_valid, predictions, zero_division=0
        )),
    }

    # Save confusion matrix.
    matrix = confusion_matrix(y_valid, predictions)
    pd.DataFrame(
        matrix,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"],
    ).to_csv(REPORTS / "baseline_oot_confusion_matrix.csv")

    # Save classification report.
    report = classification_report(
        y_valid,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    with open(
        REPORTS / "baseline_oot_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    # Save metrics.
    with open(
        REPORTS / "baseline_oot_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    # Save fitted pipeline.
    joblib.dump(
        model,
        MODELS / "baseline_logistic_regression_oot.joblib",
    )

    print("\nBASELINE VALIDATION RESULTS")
    print(json.dumps(metrics, indent=2))
    print("\nConfusion Matrix:")
    print(matrix)
    print("\nClassification Report:")
    print(classification_report(
        y_valid, predictions, zero_division=0
    ))
    print("\nBaseline model and reports saved successfully.")


if __name__ == "__main__":
    train_baseline()