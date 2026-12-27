import pandas as pd

from src.data_loader import to_snake_case
from src.data_validator import DataValidator


def sample_data():
    return pd.DataFrame({
        "unique_id": [1, 2, 3],
        "disbursed_amount": [50000, 60000, 40000],
        "asset_cost": [60000, 55000, 50000],
        "ltv": [83.33, 109.09, 80.0],
        "perform_cns_score": [650, 700, 0],
        "loan_default": [0, 1, 0],
        "disbursal_date": ["03-08-18", "26-09-18", "20-10-18"],
        "date_of_birth": ["01-01-84", "31-07-85", "20-05-90"],
    })


def test_snake_case():
    assert to_snake_case("Date.of.Birth") == "date_of_birth"
    assert to_snake_case("NO.OF_INQUIRIES") == "no_of_inquiries"


def test_valid_and_quarantined_rows():
    valid, quarantine, summary = DataValidator().validate(sample_data())
    assert len(valid) == 2
    assert len(quarantine) == 1
    assert summary["input_rows"] == 3


def test_quarantine_contains_failure_reasons():
    _, quarantine, _ = DataValidator().validate(sample_data())
    assert "validation_errors" in quarantine.columns
    assert "invalid_ltv" in quarantine.iloc[0]["validation_errors"]


def test_duplicate_ids_are_flagged():
    df = sample_data()
    df.loc[1, "unique_id"] = 1
    _, quarantine, _ = DataValidator().validate(df)
    assert len(quarantine) >= 2


def test_invalid_target_is_flagged():
    df = sample_data()
    df.loc[0, "loan_default"] = 2
    _, quarantine, _ = DataValidator().validate(df)
    assert 2 in quarantine["loan_default"].values


def test_invalid_bureau_score_is_flagged():
    df = sample_data()
    df.loc[0, "perform_cns_score"] = 950
    _, quarantine, _ = DataValidator().validate(df)
    assert 950 in quarantine["perform_cns_score"].values


def test_valid_special_bureau_score_codes():
    scores = pd.DataFrame({
        "perform_cns_score": [0, 11, 14, 15, 16, 17, 18, 300, 600, 900, 950]
    })
    failures = DataValidator()._invalid_bureau_score(scores)

    assert failures.tolist() == [
        False, False, False, False, False, False,
        False, False, False, False, True
    ]


def test_negative_sanctioned_amount_is_flagged():
    df = pd.DataFrame({
        "pri_sanctioned_amount": [-481500, 100000]
    })
    failures = DataValidator()._negative_amounts(df)

    assert failures.tolist() == [True, False]
