
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
N_BINS = 10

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
    """Build models using the established project configurations."""

    # Logistic Regression
    lr_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    lr_categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=50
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
            strategy="constant", fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=50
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
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
        "HistGradientBoosting": hist_gradient_boosting,
    }


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("Loading prepared data...")

    X = pd.read_csv(DATA / "X_train.csv")
    y = pd.read_csv(DATA / "y_train.csv").squeeze("columns")

    metadata = pd.read_csv(
        DATA / "train_clean.csv",
        usecols=["disbursal_date", "loan_default"],
    )

    if len(X) != len(y) or len(X) != len(metadata):
        raise ValueError("Feature, target and metadata row counts differ.")

    if not metadata["loan_default"].reset_index(drop=True).equals(
        y.reset_index(drop=True)
    ):
        raise ValueError("Target alignment mismatch.")

    dates = pd.to_datetime(metadata["disbursal_date"], errors="coerce")

    if dates.isna().any():
        raise ValueError("Missing or invalid disbursal dates found.")

    # August training and September calibration evaluation.
    train_mask = dates.dt.to_period("M") == "2018-08"
    valid_mask = dates.dt.to_period("M") == "2018-09"

    if not train_mask.any() or not valid_mask.any():
        raise ValueError("August or September data is missing.")

    X_train = X.loc[train_mask].copy()
    X_valid = X.loc[valid_mask].copy()

    y_train = y.loc[train_mask].copy()
    y_valid = y.loc[valid_mask].copy()

    print("\nCHRONOLOGICAL CALIBRATION ANALYSIS")
    print("----------------------------------")
    print("Training rows (August):", len(X_train))
    print("Evaluation rows (September):", len(X_valid))
    print("Training default rate:", round(y_train.mean(), 4))
    print("Evaluation default rate:", round(y_valid.mean(), 4))

    for column in ALL_CATEGORICAL:
        if column not in X.columns:
            raise ValueError(f"Missing categorical column: {column}")

        X_train[column] = X_train[column].astype("string")
        X_valid[column] = X_valid[column].astype("string")

    numerical_features = [
        column for column in X.columns
        if column not in ALL_CATEGORICAL
    ]

    hgb_columns = numerical_features + DESCRIPTIVE_CATEGORICAL

    models = build_models(numerical_features)

    metrics = []
    calibration_rows = []

    plt.figure(figsize=(9, 7))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

    for model_name, model in models.items():
        print(f"\nTraining and evaluating {model_name}...")

        if model_name == "HistGradientBoosting":
            model.fit(X_train[hgb_columns], y_train)
            probabilities = model.predict_proba(
                X_valid[hgb_columns]
            )[:, 1]
        else:
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_valid)[:, 1]

        brier = brier_score_loss(y_valid, probabilities)
        loss = log_loss(y_valid, probabilities, labels=[0, 1])
        auc = roc_auc_score(y_valid, probabilities)

        metrics.append({
            "model": model_name,
            "training_month": "2018-08",
            "evaluation_month": "2018-09",
            "roc_auc": auc,
            "brier_score": brier,
            "log_loss": loss,
        })

        fraction_positive, mean_predicted = calibration_curve(
            y_valid,
            probabilities,
            n_bins=N_BINS,
            strategy="quantile",
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=model_name,
        )

        for bin_number, (predicted, observed) in enumerate(
            zip(mean_predicted, fraction_positive),
            start=1,
        ):
            calibration_rows.append({
                "model": model_name,
                "bin": bin_number,
                "mean_predicted_probability": predicted,
                "observed_default_rate": observed,
            })

        print(f"ROC-AUC:     {auc:.6f}")
        print(f"Brier Score: {brier:.6f}")
        print(f"Log Loss:    {loss:.6f}")

    # Save metrics.
    metrics_df = pd.DataFrame(metrics).sort_values(
        "brier_score",
        ascending=True,
    )

    metrics_df.to_csv(
        REPORTS / "calibration_metrics_aug_sep.csv",
        index=False,
    )

    # Save calibration curve data.
    calibration_df = pd.DataFrame(calibration_rows)

    calibration_df.to_csv(
        REPORTS / "calibration_curve_data_aug_sep.csv",
        index=False,
    )

    # Save calibration plot.
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed default rate")
    plt.title("Model Calibration - September 2018")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORTS / "calibration_plot_aug_sep.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nMODEL CALIBRATION COMPARISON")
    print(metrics_df.round(6).to_string(index=False))

    print("\nSaved reports:")
    print("reports/calibration_metrics_aug_sep.csv")
    print("reports/calibration_curve_data_aug_sep.csv")
    print("reports/calibration_plot_aug_sep.png")


if __name__ == "__main__":
    main()
