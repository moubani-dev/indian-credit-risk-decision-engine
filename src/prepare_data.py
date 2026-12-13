from pathlib import Path
import json
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

TENURE_COLUMNS = [
    "AVERAGE.ACCT.AGE",
    "CREDIT.HISTORY.LENGTH",
]

NEGATIVE_BALANCE_COLUMNS = [
    "PRI.CURRENT.BALANCE",
    "SEC.CURRENT.BALANCE",
]


def parse_dob(value):
    """Apply the validated DOB century rule."""
    date = pd.to_datetime(value, format="%d-%m-%y", errors="raise")
    year_suffix = date.year % 100

    if year_suffix == 0:
        corrected_year = 2000
    else:
        corrected_year = 1900 + year_suffix

    return date.replace(year=corrected_year)


def tenure_to_months(value):
    """Convert values such as '1yrs 11mon' into total months."""
    if pd.isna(value):
        return pd.NA

    match = re.fullmatch(
        r"\s*(\d+)\s*yrs?\s*(\d+)\s*mon\s*",
        str(value),
        flags=re.IGNORECASE,
    )

    if not match:
        return pd.NA

    years, months = map(int, match.groups())

    if months > 11:
        return pd.NA

    return years * 12 + months


def prepare_dataset(path, is_train):
    df = pd.read_csv(path)
    original_rows = len(df)

    # Customer age at loan disbursal
    dob = df["Date.of.Birth"].map(parse_dob)
    disbursal = pd.to_datetime(
        df["DisbursalDate"],
        format="%d-%m-%y",
        errors="raise",
    )

    df["customer_age_years"] = (
        (disbursal.dt.year - dob.dt.year)
        - (
            (disbursal.dt.month < dob.dt.month)
            | (
                (disbursal.dt.month == dob.dt.month)
                & (disbursal.dt.day < dob.dt.day)
            )
        ).astype(int)
    )



    df["dob_invalid_age_flag"] = (
        (df["customer_age_years"] < 0)
        | (df["customer_age_years"] > 100)
    ).astype("int8")

    df["under_18_flag"] = (
        df["customer_age_years"] < 18
    ).astype("int8")

    # Keep the parsed disbursal date in a consistent format.
    df["disbursal_date"] = disbursal

    # Convert account tenure fields into months.
    for column in TENURE_COLUMNS:
        df[f"{column}_months"] = (
            df[column].map(tenure_to_months).astype("Int64")
        )

    # Missing employment category
    df["Employment.Type"] = (
        df["Employment.Type"].fillna("Unknown")
    )

    # Negative balances: flag, do not delete or cap.
    for column in NEGATIVE_BALANCE_COLUMNS:
        if column in df.columns:
            df[f"{column}_negative_flag"] = (
                df[column] < 0
            ).astype("int8")

    # Account-count consistency checks.
    if {
        "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS",
        "PRI.NO.OF.ACCTS",
    }.issubset(df.columns):
        df["delinquent_accounts_exceed_primary_flag"] = (
            df["DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS"]
            > df["PRI.NO.OF.ACCTS"]
        ).astype("int8")

    if "MobileNo_Avl_Flag" in df.columns:
        df["mobile_flag_constant"] = int(
            df["MobileNo_Avl_Flag"].nunique(dropna=False) == 1
        )

    # Preserve UniqueID for joining predictions to source records.
    # Do not use it as a predictive feature.
    if len(df) != original_rows:
        raise ValueError(f"Unexpected row-count change in {path.name}")

    summary = {
        "file": path.name,
        "rows": len(df),
        "columns_after_preparation": len(df.columns),
        "missing_values_after_preparation": int(
            df.isna().sum().sum()
        ),
        "under_18_records": int(df["under_18_flag"].sum()),
        "invalid_age_records": int(df["dob_invalid_age_flag"].sum()),
        "employment_unknown_records": int(
            (df["Employment.Type"] == "Unknown").sum()
        ),
        "duplicate_unique_ids": int(df["UniqueID"].duplicated().sum()),
    }

    for column in NEGATIVE_BALANCE_COLUMNS:
        flag = f"{column}_negative_flag"
        if flag in df.columns:
            summary[f"{column}_negative_records"] = int(df[flag].sum())

    anomaly_flag = "delinquent_accounts_exceed_primary_flag"
    if anomaly_flag in df.columns:
        summary["delinquent_account_anomalies"] = int(
            df[anomaly_flag].sum()
        )

    if is_train:
        summary["target_distribution"] = {
            str(key): int(value)
            for key, value in df["loan_default"]
            .value_counts(dropna=False)
            .sort_index()
            .items()
        }

    # Remove source text columns after deriving structured features.
    df = df.drop(
        columns=["Date.of.Birth", "DisbursalDate", *TENURE_COLUMNS]
    )

    return df, summary


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    train, train_summary = prepare_dataset(
        RAW / "train.csv", is_train=True
    )
    test, test_summary = prepare_dataset(
        RAW / "test.csv", is_train=False
    )

    train.to_csv(PROCESSED / "train_clean.csv", index=False)
    test.to_csv(PROCESSED / "test_clean.csv", index=False)

    report = {
        "train": train_summary,
        "test": test_summary,
        "notes": [
            "Raw datasets were not modified.",
            "No records were deleted.",
            "Negative balances and account anomalies were flagged, not corrected.",
            "UniqueID is retained for record linkage, not as a predictive feature.",
            "MobileNo_Avl_Flag is constant in the audited training data and should be excluded from predictive features.",
            "The under-18 test record is retained and flagged for investigation.",
        ],
    }

    with open(
        PROCESSED / "preparation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))
    print("\nPrepared datasets saved to data/processed/")


if __name__ == "__main__":
    main()
