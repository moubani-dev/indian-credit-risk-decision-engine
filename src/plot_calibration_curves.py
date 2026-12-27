
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42


def main():
    X = pd.read_csv(DATA / "X_train.csv")
    y = pd.read_csv(DATA / "y_train.csv").squeeze("columns")

    _, X_valid, _, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = {
        "Logistic Regression": "baseline_logistic_regression.joblib",
        "Random Forest": "random_forest.joblib",
        "HistGradientBoosting": "hist_gradient_boosting.joblib",
    }

    plt.figure(figsize=(9, 7))

    for name, filename in models.items():
        model = joblib.load(MODELS / filename)
        probabilities = model.predict_proba(X_valid)[:, 1]

        fraction_positive, mean_predicted = calibration_curve(
            y_valid,
            probabilities,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=name
        )

        print(f"\n{name}")
        print(f"Minimum probability: {probabilities.min():.4f}")
        print(f"Maximum probability: {probabilities.max():.4f}")
        print(f"Mean probability: {probabilities.mean():.4f}")

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted default probability")
    plt.ylabel("Observed default rate")
    plt.title("Model Calibration Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = REPORTS / "calibration_curves.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"\nCalibration plot saved: {output_path}")


if __name__ == "__main__":
    main()
