from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
N_REPEATS = 5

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
    """Use the same model configurations as calibration analysis."""

    lr_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numerical_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant", fill_value="Unknown"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore", min_frequency=50
            )),
        ]), ALL_CATEGORICAL),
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

    rf_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ]), numerical_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant", fill_value="Unknown"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore", min_frequency=50
            )),
        ]), ALL_CATEGORICAL),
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

    hgb_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ]), numerical_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant", fill_value="Unknown"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=50,
                sparse_output=False,
            )),
        ]), DESCRIPTIVE_CATEGORICAL),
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

    train_mask = dates.dt.to_period("M") == "2018-08"
    valid_mask = dates.dt.to_period("M") == "2018-09"

    if not train_mask.any() or not valid_mask.any():
        raise ValueError("August or September data is missing.")

    X_train = X.loc[train_mask].copy()
    X_valid = X.loc[valid_mask].copy()
    y_train = y.loc[train_mask].copy()
    y_valid = y.loc[valid_mask].copy()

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

    print("\nCHRONOLOGICAL PERMUTATION IMPORTANCE")
    print("------------------------------------")
    print("Training month: August 2018")
    print("Evaluation month: September 2018")
    print("Training rows:", len(X_train))
    print("Evaluation rows:", len(X_valid))
    print("Training default rate:", round(y_train.mean(), 4))
    print("Evaluation default rate:", round(y_valid.mean(), 4))

    all_results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        if model_name == "HistGradientBoosting":
            model_X_train = X_train[hgb_columns]
            model_X_valid = X_valid[hgb_columns]
        else:
            model_X_train = X_train
            model_X_valid = X_valid

        model.fit(model_X_train, y_train)

        baseline_probabilities = model.predict_proba(
            model_X_valid
        )[:, 1]

        baseline_auc = roc_auc_score(
            y_valid,
            baseline_probabilities,
        )

        print(f"September baseline ROC-AUC: {baseline_auc:.6f}")
        print("Calculating permutation importance...")

        result = permutation_importance(
            estimator=model,
            X=model_X_valid,
            y=y_valid,
            scoring="roc_auc",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

        importance_df = pd.DataFrame({
            "feature": model_X_valid.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })

        importance_df = importance_df.sort_values(
            "importance_mean",
            ascending=False,
        ).reset_index(drop=True)

        importance_df.insert(0, "rank", range(1, len(importance_df) + 1))
        importance_df["model"] = model_name
        importance_df["training_month"] = "2018-08"
        importance_df["evaluation_month"] = "2018-09"
        importance_df["baseline_roc_auc"] = baseline_auc

        safe_name = model_name.lower().replace(" ", "_")

        output_path = (
            REPORTS
            / f"{safe_name}_permutation_importance_aug_sep.csv"
        )

        importance_df.to_csv(output_path, index=False)

        all_results.append(importance_df)

        print("\nTop 10 features:")
        print(
            importance_df[
                ["rank", "feature", "importance_mean", "importance_std"]
            ].head(10).round(6).to_string(index=False)
        )

        print("Saved:", output_path.relative_to(ROOT))

    comparison_df = pd.concat(all_results, ignore_index=True)

    comparison_path = (
        REPORTS / "permutation_importance_comparison_aug_sep.csv"
    )

    comparison_df.to_csv(comparison_path, index=False)

    print("\nPermutation importance analysis completed.")
    print("Saved:", comparison_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
