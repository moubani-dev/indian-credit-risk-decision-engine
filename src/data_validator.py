"""Rule-based validation and quarantine for vehicle-loan datasets."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataValidator:
    """Validate loan records without silently deleting failed records."""

    def __init__(self):
        self.rules = {
            "missing_loan_id": self._missing_id,
            "duplicate_loan_id": self._duplicate_id,
            "missing_required_values": self._missing_required,
            "invalid_ltv": self._invalid_ltv,
            "invalid_asset_cost": self._invalid_asset_cost,
            "disbursed_exceeds_asset_cost": self._disbursed_exceeds_asset,
            "invalid_bureau_score": self._invalid_bureau_score,
            "invalid_target": self._invalid_target,
            "invalid_binary_flags": self._invalid_binary_flags,
            "negative_amounts": self._negative_amounts,
            "negative_account_counts": self._negative_account_counts,
            "active_accounts_exceed_total": self._active_exceed_total,
            "overdue_accounts_exceed_total": self._overdue_exceed_total,
            "invalid_disbursal_date": self._invalid_disbursal_date,
            "invalid_birth_date": self._invalid_birth_date,
        }

    @staticmethod
    def _mask(df, condition):
        return pd.Series(condition, index=df.index).fillna(True).astype(bool)

    def _missing_id(self, df):
        return df["unique_id"].isna() if "unique_id" in df else pd.Series(True, index=df.index)

    def _duplicate_id(self, df):
        return df["unique_id"].duplicated(keep=False) if "unique_id" in df else pd.Series(False, index=df.index)

    def _missing_required(self, df):
        columns = [
            c for c in ["disbursed_amount", "asset_cost", "ltv"]
            if c in df.columns
        ]
        return df[columns].isna().any(axis=1) if columns else pd.Series(True, index=df.index)

    def _invalid_ltv(self, df):
        return ~df["ltv"].between(0, 100) if "ltv" in df else pd.Series(True, index=df.index)

    def _invalid_asset_cost(self, df):
        return df["asset_cost"].le(0) if "asset_cost" in df else pd.Series(True, index=df.index)

    def _disbursed_exceeds_asset(self, df):
        if {"disbursed_amount", "asset_cost"}.issubset(df.columns):
            return df["disbursed_amount"] > df["asset_cost"]
        return pd.Series(False, index=df.index)

    def _invalid_bureau_score(self, df):
        if "perform_cns_score" not in df:
            return pd.Series(True, index=df.index)
        score = df["perform_cns_score"]
        valid_special_codes = [0, 11, 14, 15, 16, 17, 18]
        valid_regular_scores = score.between(300, 900)
        return score.notna() & ~(score.isin(valid_special_codes) | valid_regular_scores)

    def _invalid_target(self, df):
        if "loan_default" not in df:
            return pd.Series(False, index=df.index)
        return ~df["loan_default"].isin([0, 1])

    def _invalid_binary_flags(self, df):
        columns = [
            c for c in [
                "mobile_no_avl_flag", "aadhar_flag", "pan_flag",
                "voter_id_flag", "driving_flag", "passport_flag"
            ] if c in df.columns
        ]
        return ~df[columns].isin([0, 1]).all(axis=1) if columns else pd.Series(False, index=df.index)

    def _negative_amounts(self, df):
        columns = [
            c for c in [
                "disbursed_amount", "asset_cost", "pri_sanctioned_amount",
                "pri_disbursed_amount", "sec_sanctioned_amount",
                "sec_disbursed_amount", "primary_instal_amt", "sec_instal_amt"
            ] if c in df.columns
        ]
        return df[columns].lt(0).any(axis=1) if columns else pd.Series(False, index=df.index)

    def _negative_account_counts(self, df):
        columns = [
            c for c in [
                "pri_no_of_accts", "pri_active_accts", "pri_overdue_accts",
                "sec_no_of_accts", "sec_active_accts", "sec_overdue_accts",
                "new_accts_in_last_six_months",
                "delinquent_accts_in_last_six_months", "no_of_inquiries"
            ] if c in df.columns
        ]
        return df[columns].lt(0).any(axis=1) if columns else pd.Series(False, index=df.index)

    def _active_exceed_total(self, df):
        pairs = [
            ("pri_active_accts", "pri_no_of_accts"),
            ("sec_active_accts", "sec_no_of_accts")
        ]
        result = pd.Series(False, index=df.index)
        for active, total in pairs:
            if active in df and total in df:
                result |= df[active] > df[total]
        return result

    def _overdue_exceed_total(self, df):
        pairs = [
            ("pri_overdue_accts", "pri_no_of_accts"),
            ("sec_overdue_accts", "sec_no_of_accts")
        ]
        result = pd.Series(False, index=df.index)
        for overdue, total in pairs:
            if overdue in df and total in df:
                result |= df[overdue] > df[total]
        return result

    def _invalid_disbursal_date(self, df):
        if "disbursal_date" not in df:
            return pd.Series(True, index=df.index)
        parsed = pd.to_datetime(df["disbursal_date"], format="%d-%m-%y", errors="coerce")
        return parsed.isna()

    def _invalid_birth_date(self, df):
        if "date_of_birth" not in df:
            return pd.Series(True, index=df.index)
        parsed = pd.to_datetime(df["date_of_birth"], format="%d-%m-%y", errors="coerce")
        return parsed.isna()

    def validate(self, df: pd.DataFrame):
        """Return valid rows, quarantined rows and a rule summary."""
        result = df.copy()
        result["_source_row"] = range(2, len(result) + 2)

        failures = {}
        for name, rule in self.rules.items():
            failures[name] = self._mask(result, rule(result))

        failure_frame = pd.DataFrame(failures, index=result.index)
        failed = failure_frame.any(axis=1)

        result["validation_errors"] = failure_frame.apply(
            lambda row: ";".join(row.index[row].tolist()), axis=1
        )

        quarantine = result.loc[failed].copy()
        valid = result.loc[~failed].copy()

        summary = {
            "input_rows": int(len(df)),
            "valid_rows": int(len(valid)),
            "quarantined_rows": int(len(quarantine)),
            "rule_failures": {
                name: int(mask.sum()) for name, mask in failures.items()
            }
        }

        logger.info(
            "Validation completed: %d valid, %d quarantined",
            len(valid), len(quarantine)
        )
        return valid, quarantine, summary

    @staticmethod
    def save_quarantine(df: pd.DataFrame, path: str):
        """Persist failed rows and their validation reasons."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destination, index=False)
