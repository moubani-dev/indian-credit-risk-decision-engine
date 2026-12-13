
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

TARGET = "loan_default"

DROP_COLUMNS = [
    "UniqueID",
    TARGET,
    "MobileNo_Avl_Flag",
    "dob_invalid_age_flag",
    "under_18_flag",
    "mobile_flag_constant",
    "disbursal_date",
]

CATEGORICAL_COLUMNS = [
    "Employment.Type",
    "PERFORM_CNS.SCORE.DESCRIPTION",
    "branch_id",
    "supplier_id",
    "manufacturer_id",
    "Current_pincode_ID",
    "State_ID",
    "Employee_code_ID",
]


def build_features():
    train = pd.read_csv(PROCESSED / "train_clean.csv")
    test = pd.read_csv(PROCESSED / "test_clean.csv")

    # Extract month and year from disbursal date.
    for df in (train, test):
        date = pd.to_datetime(
            df["disbursal_date"], errors="raise"
        )
        df["disbursal_month"] = date.dt.month
        df["disbursal_year"] = date.dt.year

    # Separate target and predictors.
    y = train[TARGET].copy()

    X_train = train.drop(columns=DROP_COLUMNS)

    X_test = test.drop(
        columns=[col for col in DROP_COLUMNS if col in test.columns]
    )

    # Convert identifier and category columns to categorical data.
    for column in CATEGORICAL_COLUMNS:
        X_train[column] = (
            X_train[column].astype("string").fillna("Unknown")
        )
        X_test[column] = (
            X_test[column].astype("string").fillna("Unknown")
        )

    # Validate matching feature columns.
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test columns do not match.")

    # Validate missing values.
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values found in model features.")

    if y.isna().any():
        raise ValueError("Missing target values found.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    # Save model-ready datasets.
    X_train.to_csv(PROCESSED / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED / "X_test.csv", index=False)
    y.to_csv(PROCESSED / "y_train.csv", index=False)

    metadata = {
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "feature_count": X_train.shape[1],
        "categorical_features": CATEGORICAL_COLUMNS,
        "target": TARGET,
        "excluded_columns": DROP_COLUMNS,
        "target_distribution": {
            str(k): int(v)
            for k, v in y.value_counts().sort_index().items()
        },
    }

    with open(
        PROCESSED / "feature_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    print(json.dumps(metadata, indent=2))
    print("\nModel-ready datasets created successfully.")


if __name__ == "__main__":
    build_features()
