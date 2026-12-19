
from pathlib import Path
import json

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)


def main():
    # Load trained models
    logistic_model = joblib.load(
        MODELS / "baseline_logistic_regression_oot.joblib"
    )
    rf_model = joblib.load(
        MODELS / "random_forest_oot.joblib"
    )

    # Extract Logistic Regression feature names and coefficients
    lr_preprocessor = logistic_model.named_steps["preprocessor"]
    lr_classifier = logistic_model.named_steps["classifier"]

    lr_features = lr_preprocessor.get_feature_names_out()
    lr_coefficients = lr_classifier.coef_[0]

    if len(lr_features) != len(lr_coefficients):
        raise ValueError("Logistic Regression feature count mismatch.")

    lr_df = pd.DataFrame({
        "feature": lr_features,
        "coefficient": lr_coefficients,
    })

    lr_df["abs_coefficient"] = lr_df["coefficient"].abs()
    lr_df["direction"] = lr_df["coefficient"].apply(
        lambda x: "Increases default score" if x > 0
        else "Decreases default score" if x < 0
        else "No effect"
    )

    lr_df = lr_df.sort_values(
        "abs_coefficient", ascending=False
    )

    lr_df.to_csv(
        REPORTS / "logistic_regression_coefficients.csv",
        index=False
    )

    # Extract Random Forest feature importances
    rf_preprocessor = rf_model.named_steps["preprocessor"]
    rf_classifier = rf_model.named_steps["classifier"]

    rf_features = rf_preprocessor.get_feature_names_out()
    rf_importances = rf_classifier.feature_importances_

    if len(rf_features) != len(rf_importances):
        raise ValueError("Random Forest feature count mismatch.")

    rf_df = pd.DataFrame({
        "feature": rf_features,
        "importance": rf_importances,
    })

    rf_df = rf_df.sort_values(
        "importance", ascending=False
    )

    rf_df.to_csv(
        REPORTS / "random_forest_feature_importance.csv",
        index=False
    )

    # Build a compact JSON summary
    positive = (
        lr_df[lr_df["coefficient"] > 0]
        .sort_values("coefficient", ascending=False)
        .head(20)
    )

    negative = (
        lr_df[lr_df["coefficient"] < 0]
        .sort_values("coefficient")
        .head(20)
    )

    rf_top = rf_df.head(20)

    summary = {
        "logistic_regression": {
            "top_positive_coefficients": [
                {
                    "feature": str(row.feature),
                    "coefficient": float(row.coefficient),
                }
                for row in positive.itertuples()
            ],
            "top_negative_coefficients": [
                {
                    "feature": str(row.feature),
                    "coefficient": float(row.coefficient),
                }
                for row in negative.itertuples()
            ],
        },
        "random_forest": {
            "top_features": [
                {
                    "feature": str(row.feature),
                    "importance": float(row.importance),
                }
                for row in rf_top.itertuples()
            ]
        },
        "interpretation_notes": [
            "Positive logistic coefficients increase predicted default log-odds.",
            "Negative logistic coefficients decrease predicted default log-odds.",
            "Logistic coefficients are conditional model associations, not causal effects.",
            "Random Forest impurity importance measures model split contribution, not causality.",
            "One-hot encoded and standardized numeric coefficients should not be compared as identical effect sizes."
        ]
    }

    with open(
        REPORTS / "top_features_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    # Display results
    print("\nTOP 15 POSITIVE LOGISTIC REGRESSION COEFFICIENTS")
    print(positive.head(15).to_string(index=False))

    print("\nTOP 15 NEGATIVE LOGISTIC REGRESSION COEFFICIENTS")
    print(negative.head(15).to_string(index=False))

    print("\nTOP 15 RANDOM FOREST FEATURES")
    print(rf_top.head(15).to_string(index=False))

    print("\nFeature importance analysis completed.")
    print(f"Reports saved in: {REPORTS}")


if __name__ == "__main__":
    main()
