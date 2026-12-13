
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42

THRESHOLDS = [
    0.05, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.35, 0.40,
    0.45, 0.50,
]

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


def build_models(numerical_features):
    """Create the three models using existing project configurations."""

    # Logistic Regression
    lr_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    lr_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown",
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=50,
        )),
    ])

    lr_preprocessor = ColumnTransformer([
        ("numeric", lr_numeric, numerical_features),
        ("categorical", lr_categorical, ALL_CATEGORICAL),
    ])

    logistic_regression = Pipeline([
        ("preprocessor", lr_preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="saga",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            tol=1e-3,
        )),
    ])

    # Random Forest
    rf_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    rf_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown",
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

    # HistGradientBoosting
    hgb_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    hgb_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown",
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

    hist_gradient_boosting = Pipeline([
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

    return {
        "Logistic_Regression": logistic_regression,
        "Random_Forest": random_forest,
        "HistGradientBoosting": hist_gradient_boosting,
    }


def analyze_thresholds():
    REPORTS.mkdir(parents=True, exist_ok=True)

    # Load features and target.
    X = pd.read_csv(PROCESSED / "X_train.csv")
    y = pd.read_csv(PROCESSED / "y_train.csv").squeeze("columns")

    # Load chronological metadata.
    metadata = pd.read_csv(
        PROCESSED / "train_clean.csv",
        usecols=["disbursal_date", "loan_default"],
    )

    if len(X) != len(y) or len(X) != len(metadata):
        raise ValueError("Feature, target, and metadata row counts differ.")

    if not metadata["loan_default"].reset_index(drop=True).equals(
        y.reset_index(drop=True)
    ):
        raise ValueError("Target alignment mismatch.")

    dates = pd.to_datetime(metadata["disbursal_date"], errors="coerce")

    if dates.isna().any():
        raise ValueError("Invalid or missing disbursal dates found.")

    # Select August for training and September for threshold tuning.
    train_mask = dates.dt.to_period("M") == "2018-08"
    tuning_mask = dates.dt.to_period("M") == "2018-09"

    if not train_mask.any() or not tuning_mask.any():
        raise ValueError("August training or September tuning data is missing.")

    X_train = X.loc[train_mask].copy()
    y_train = y.loc[train_mask].copy()

    X_tuning = X.loc[tuning_mask].copy()
    y_tuning = y.loc[tuning_mask].copy()

    print("AUGUST-SEPTEMBER THRESHOLD ANALYSIS")
    print("----------------------------------")
    print("Training rows (August):", len(X_train))
    print("Threshold tuning rows (September):", len(X_tuning))
    print("Training default rate:", round(y_train.mean(), 4))
    print("Tuning default rate:", round(y_tuning.mean(), 4))

    # Restore categorical data types.
    for column in ALL_CATEGORICAL:
        if column not in X.columns:
            raise ValueError(f"Missing categorical column: {column}")

        X_train[column] = X_train[column].astype("string")
        X_tuning[column] = X_tuning[column].astype("string")

    numerical_features = [
        column for column in X.columns
        if column not in ALL_CATEGORICAL
    ]

    hgb_columns = numerical_features + DESCRIPTIVE_CATEGORICAL

    models = build_models(numerical_features)

    results = []

    for name, model in models.items():
        print(f"\nTraining {name} on August data...")

        if name == "HistGradientBoosting":
            model.fit(X_train[hgb_columns], y_train)
            probabilities = model.predict_proba(
                X_tuning[hgb_columns]
            )[:, 1]
        else:
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_tuning)[:, 1]

        print(f"{name} September probability distribution:")
        print(
            pd.Series(probabilities).describe(
                percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
            ).round(4).to_string()
        )

        for threshold in THRESHOLDS:
            predictions = (probabilities >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_tuning,
                predictions,
                labels=[0, 1],
            ).ravel()

            results.append({
                "model": name,
                "training_month": "2018-08",
                "tuning_month": "2018-09",
                "threshold": threshold,
                "precision": precision_score(
                    y_tuning, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_tuning, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_tuning, predictions, zero_division=0
                ),
                "predicted_defaults": int(predictions.sum()),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn),
            })

        print(f"{name} completed.")

    results_df = pd.DataFrame(results)

    output_path = REPORTS / "threshold_analysis_aug_sep.csv"
    results_df.to_csv(output_path, index=False)

    print("\nTHRESHOLD COMPARISON")
    print(
        results_df[
            ["model", "threshold", "precision", "recall",
             "f1", "predicted_defaults"]
        ].round(4).to_string(index=False)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    analyze_thresholds()
