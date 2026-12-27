"""Generate Phase 02 data dictionary and data quality documentation."""

from pathlib import Path

import pandas as pd

from src.data_loader import DataLoader, to_snake_case

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def markdown_table(df):
    """Convert a DataFrame to a Markdown table."""
    return df.to_markdown(index=False)


def build_dictionary(train, test, dictionary):
    """Build a business dictionary for all source variables."""
    descriptions = {
        to_snake_case(name): description
        for name, description in zip(
            dictionary["variable_name"], dictionary["description"]
        )
    }

    # The source dictionary omits the '_id' suffix used by the dataset.
    descriptions["current_pincode_id"] = descriptions.pop(
        "current_pincode"
    )

    rows = []
    for column in train.columns:
        original_name = next(
            (
                name for name in dictionary["variable_name"]
                if to_snake_case(name) == column
            ),
            "Current_pincode"
            if column == "current_pincode_id" else column,
        )

        rows.append({
            "Dataset column": column,
            "Original variable name": original_name,
            "Business description": descriptions.get(
                column, "Description not available in source dictionary."
            ),
            "Inferred train dtype": str(train[column].dtype),
            "Inferred test dtype": (
                str(test[column].dtype) if column in test else "Not present"
            ),
            "Missing in train": int(train[column].isna().sum()),
            "Missing in test": (
                int(test[column].isna().sum()) if column in test else "N/A"
            ),
        })

    return pd.DataFrame(rows)


def issue_and_fix(column, series, null_pct):
    """Return a cautious issue and treatment note for a column."""
    if null_pct > 0:
        issue = f"{null_pct:.2f}% missing values"
        fix = "Investigate missingness; apply a documented, train-fitted treatment."
    else:
        issue = "No missing values observed"
        fix = "No missing-value treatment required."

    if column == "employment_type" and null_pct > 0:
        fix = "Retain missingness information and use an explicit Unknown category."
    elif column in {"date_of_birth", "disbursal_date"}:
        issue += "; stored as text dates"
        fix = "Parse using the documented DD-MM-YY convention and validate dates."
    elif column in {"average_acct_age", "credit_history_length"}:
        issue += "; stored as duration text"
        fix = "Convert years and months to a numeric month representation."
    elif column == "perform_cns_score":
        issue += "; special bureau codes require separate interpretation"
        fix = "Keep special codes distinct from regular bureau scores."
    elif column in {"pri_current_balance", "sec_current_balance"}:
        issue += "; negative balances require investigation"
        fix = "Preserve and flag for business review; do not silently discard."
    elif column == "current_pincode_id":
        issue += "; source dictionary uses Current_pincode without _ID"
        fix = "Document the source-to-dataset name mapping."

    amount_columns = {
        "disbursed_amount", "asset_cost", "pri_sanctioned_amount",
        "pri_disbursed_amount", "sec_sanctioned_amount",
        "sec_disbursed_amount", "primary_instal_amt", "sec_instal_amt"
    }

    if column in amount_columns and pd.to_numeric(
        series, errors="coerce"
    ).lt(0).any():
        issue += "; negative values observed"
        fix = (
            "Investigate negative amounts and quarantine affected "
            "records under the validation rule."
        )

    return issue, fix


def build_quality_profile(datasets):
    """Build one profile row per column per dataset."""
    rows = []

    for dataset_name, df in datasets.items():
        for column in df.columns:
            series = df[column]
            null_pct = series.isna().mean() * 100
            numeric = pd.to_numeric(series, errors="coerce")
            is_numeric = pd.api.types.is_numeric_dtype(series)

            zero_pct = (
                (numeric == 0).mean() * 100 if is_numeric else None
            )
            minimum = numeric.min() if is_numeric and numeric.notna().any() else None
            maximum = numeric.max() if is_numeric and numeric.notna().any() else None

            issue, fix = issue_and_fix(column, series, null_pct)

            rows.append({
                "Dataset": dataset_name,
                "Column": column,
                "Inferred dtype": str(series.dtype),
                "Null %": round(null_pct, 4),
                "Zero %": round(zero_pct, 4) if zero_pct is not None else "N/A",
                "Unique values": int(series.nunique(dropna=True)),
                "Minimum": minimum if minimum is not None else "N/A",
                "Maximum": maximum if maximum is not None else "N/A",
                "Issue": issue,
                "Recommended fix": fix,
            })

    return pd.DataFrame(rows)


def main():
    loader = DataLoader(
        ROOT / "data/raw/train.csv",
        ROOT / "data/raw/test.csv",
        ROOT / "data/raw/data_dictionary.csv",
    )
    train, test, dictionary = loader.load_all()

    DOCS.mkdir(parents=True, exist_ok=True)

    dictionary_df = build_dictionary(train, test, dictionary)
    quality_df = build_quality_profile({
        "train": train,
        "test": test,
    })

    dictionary_path = DOCS / "data_dictionary.md"
    quality_path = DOCS / "data_quality_report.md"

    dictionary_text = [
        "# Data Dictionary",
        "",
        "## Source and scope",
        "",
        "This document describes the 41 variables in the vehicle-loan "
        "training dataset. Business descriptions are taken from the supplied "
        "data dictionary. Data types are pandas-inferred types, not enforced "
        "schema declarations.",
        "",
        "The test dataset contains the same 40 features, without the "
        "`loan_default` target.",
        "",
        "## Source naming discrepancy",
        "",
        "The source dictionary calls the PIN-code field `Current_pincode`, "
        "while the dataset calls it `Current_pincode_ID`. The standardised "
        "dataset column is `current_pincode_id`. These names are mapped "
        "as the same field for documentation; the source files are unchanged.",
        "",
        "## Variable reference",
        "",
        markdown_table(dictionary_df),
        "",
    ]

    quality_text = [
        "# Data Quality Report",
        "",
        "## Scope and method",
        "",
        "This report profiles the raw training and test datasets before "
        "cleaning. Null percentage, unique-value count and numeric "
        "minimum/maximum are calculated from the loaded data. Zero "
        "percentage and numeric min/max are marked N/A for non-numeric "
        "columns. Dtypes are inferred by pandas.",
        "",
        "## Dataset dimensions",
        "",
        f"- Training: {len(train):,} rows × {len(train.columns)} columns.",
        f"- Test: {len(test):,} rows × {len(test.columns)} columns.",
        f"- Data dictionary: {len(dictionary):,} entries.",
        "",
        "## Column-level profile",
        "",
        "Each dataset column has its own row. Issue and treatment notes "
        "are diagnostic recommendations, not claims that a treatment "
        "has already been applied.",
        "",
        markdown_table(quality_df),
        "",
        "## Interpretation notes",
        "",
        "- `employment_type` has missing values; an explicit Unknown "
        "category is a possible treatment.",
        "- Date fields and account-history durations are stored as text "
        "in the raw datasets.",
        "- Bureau score 0 is a special code meaning no bureau history "
        "is available; it is not a regular score.",
        "- Negative current balances should be investigated and preserved "
        "unless a documented business rule justifies exclusion.",
        "- The PIN-code field has a source dictionary naming discrepancy "
        "documented above.",
        "",
        "## Limitations",
        "",
        "This profile does not itself prove that a value is valid or invalid. "
        "Validation outcomes are recorded separately by the DataValidator "
        "pipeline. Recommended treatments must be reviewed and applied "
        "in the appropriate cleaning phase.",
        "",
    ]

    dictionary_path.write_text("\n".join(dictionary_text), encoding="utf-8")
    quality_path.write_text("\n".join(quality_text), encoding="utf-8")

    print(f"Created: {dictionary_path}")
    print(f"Created: {quality_path}")
    print(f"Dictionary variables: {len(dictionary_df)}")
    print(f"Quality profile rows: {len(quality_df)}")


if __name__ == "__main__":
    main()
