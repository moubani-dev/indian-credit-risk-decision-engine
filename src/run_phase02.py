"""Execute the Phase 02 ingestion, validation and reporting pipeline."""

import json
import logging
from pathlib import Path

import pandas as pd

from src.data_loader import DataLoader
from src.data_validator import DataValidator

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


def build_quality_report(datasets):
    """Create a column-level profile for each supplied dataset."""
    rows = []
    for dataset_name, df in datasets.items():
        for column in df.columns:
            series = df[column]
            numeric = pd.to_numeric(series, errors="coerce")
            rows.append({
                "dataset": dataset_name,
                "column": column,
                "null_pct": round(series.isna().mean() * 100, 4),
                "zero_pct": round((numeric == 0).mean() * 100, 4),
                "unique_values": int(series.nunique(dropna=True)),
                "minimum": numeric.min() if numeric.notna().any() else "",
                "maximum": numeric.max() if numeric.notna().any() else "",
                "dtype": str(series.dtype),
            })
    return pd.DataFrame(rows)


def main():
    loader = DataLoader(
        ROOT / "data/raw/train.csv",
        ROOT / "data/raw/test.csv",
        ROOT / "data/raw/data_dictionary.csv"
    )
    train, test, dictionary = loader.load_all()

    validator = DataValidator()
    valid_train, quarantine_train, train_summary = validator.validate(train)
    valid_test, quarantine_test, test_summary = validator.validate(test)

    processed = ROOT / "data/processed"
    quarantine_dir = ROOT / "data/quarantine"
    reports = ROOT / "reports"
    for folder in [processed, quarantine_dir, reports]:
        folder.mkdir(parents=True, exist_ok=True)

    valid_train.to_csv(processed / "train_validated.csv", index=False)
    valid_test.to_csv(processed / "test_validated.csv", index=False)
    validator.save_quarantine(
        quarantine_train, quarantine_dir / "train_quarantine.csv"
    )
    validator.save_quarantine(
        quarantine_test, quarantine_dir / "test_quarantine.csv"
    )

    quality = build_quality_report({
        "train": train,
        "test": test,
        "data_dictionary": dictionary
    })
    quality.to_csv(reports / "data_quality_profile.csv", index=False)

    summary = {
        "train": train_summary,
        "test": test_summary,
        "dictionary_rows": int(len(dictionary)),
        "dictionary_columns": list(dictionary.columns),
        "column_profile": "reports/data_quality_profile.csv",
        "quarantine_directory": "data/quarantine"
    }
    with open(reports / "phase02_validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("\nPhase 02 ingestion and validation pipeline completed.")


if __name__ == "__main__":
    main()
