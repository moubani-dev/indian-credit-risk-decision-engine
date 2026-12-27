"""Database loader for the Indian Credit Risk Decision Engine."""

import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/credit_risk.db"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_date(value):
    if pd.isna(value) or not str(value).strip():
        return None
    return datetime.strptime(str(value), "%d-%m-%y").date()


def duration_months(value):
    if pd.isna(value):
        return None
    match = re.fullmatch(r"\s*(\d+)yrs\s*(\d+)mon\s*", str(value))
    if not match:
        return None
    return int(match.group(1)) * 12 + int(match.group(2))


def clean(value):
    return None if pd.isna(value) else value


class DatabaseLoader:
    """Load validated training and testing datasets into SQLite."""

    def __init__(self, db_path=DB_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")

    def close(self):
        self.conn.close()

    def load(self):
        train = pd.read_csv(
            ROOT / "data/processed/train_validated.csv", low_memory=False
        )
        test = pd.read_csv(
            ROOT / "data/processed/test_validated.csv", low_memory=False
        )

        existing = self.conn.execute(
            "SELECT COUNT(*) FROM fact_loans"
        ).fetchone()[0]

        if existing:
            raise RuntimeError(
                f"Database already contains {existing} loans. "
                "Refusing duplicate loading."
            )

        all_data = pd.concat([train, test], ignore_index=True)

        dimension_specs = {
            "dim_branch": ("branch_id", "branch_key"),
            "dim_dealer": ("supplier_id", "dealer_key"),
            "dim_employee": ("employee_code_id", "employee_key"),
            "dim_manufacturer": ("manufacturer_id", "manufacturer_key"),
            "dim_state": ("state_id", "state_key"),
        }

        try:
            with self.conn:
                maps = {}

                for table, (source, key) in dimension_specs.items():
                    values = sorted(all_data[source].dropna().unique())
                    self.conn.executemany(
                        f"INSERT INTO {table} ({source}) VALUES (?)",
                        [(int(v),) for v in values],
                    )
                    maps[source] = dict(
                        self.conn.execute(
                            f"SELECT {source}, {key} FROM {table}"
                        ).fetchall()
                    )

                dates = set()
                for column in ("disbursal_date", "date_of_birth"):
                    for value in all_data[column].dropna():
                        dates.add(parse_date(value))

                dates.discard(None)

                for d in sorted(dates):
                    self.conn.execute(
                        """INSERT INTO dim_date
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            int(d.strftime("%Y%m%d")),
                            d.isoformat(),
                            d.year,
                            (d.month - 1) // 3 + 1,
                            d.month,
                            d.strftime("%B"),
                            d.isocalendar().week,
                            d.day,
                            d.strftime("%A"),
                            int(d.weekday() >= 5),
                        ),
                    )

                date_map = dict(
                    self.conn.execute(
                        "SELECT full_date, date_key FROM dim_date"
                    ).fetchall()
                )

                bands = sorted(
                    all_data["perform_cns_score_description"]
                    .dropna().astype(str).unique()
                )

                self.conn.executemany(
                    "INSERT INTO dim_bureau_band (bureau_band) VALUES (?)",
                    [(band,) for band in bands],
                )

                band_map = dict(
                    self.conn.execute(
                        """SELECT bureau_band, bureau_band_key
                        FROM dim_bureau_band"""
                    ).fetchall()
                )

                columns = [
                    "loan_id", "branch_key", "dealer_key", "employee_key",
                    "manufacturer_key", "state_key", "disbursal_date_key",
                    "birth_date_key", "bureau_band_key", "disbursed_amount",
                    "asset_cost", "ltv", "employment_type", "perform_cns_score",
                    "mobile_no_avl_flag", "aadhar_flag", "pan_flag",
                    "voter_id_flag", "driving_flag", "passport_flag",
                    "pri_no_of_accts", "pri_active_accts", "pri_overdue_accts",
                    "pri_current_balance", "pri_sanctioned_amount",
                    "pri_disbursed_amount", "sec_no_of_accts",
                    "sec_active_accts", "sec_overdue_accts",
                    "sec_current_balance", "sec_sanctioned_amount",
                    "sec_disbursed_amount", "primary_instal_amt",
                    "sec_instal_amt", "new_accts_in_last_six_months",
                    "delinquent_accts_in_last_six_months",
                    "average_acct_age_months", "credit_history_length_months",
                    "no_of_inquiries", "loan_default",
                ]

                sql = (
                    f"INSERT INTO fact_loans ({','.join(columns)}) "
                    f"VALUES ({','.join('?' for _ in columns)})"
                )

                source_columns = [
                    "pri_no_of_accts", "pri_active_accts",
                    "pri_overdue_accts", "pri_current_balance",
                    "pri_sanctioned_amount", "pri_disbursed_amount",
                    "sec_no_of_accts", "sec_active_accts",
                    "sec_overdue_accts", "sec_current_balance",
                    "sec_sanctioned_amount", "sec_disbursed_amount",
                    "primary_instal_amt", "sec_instal_amt",
                    "new_accts_in_last_six_months",
                    "delinquent_accts_in_last_six_months",
                    "no_of_inquiries",
                ]

                for label, frame in (("train", train), ("test", test)):
                    records = []

                    for row in frame.to_dict("records"):
                        disbursal = parse_date(row["disbursal_date"])
                        dob = parse_date(row["date_of_birth"])
                        band = str(row["perform_cns_score_description"])

                        record = [
                            int(row["unique_id"]),
                            maps["branch_id"][int(row["branch_id"])],
                            maps["supplier_id"][int(row["supplier_id"])],
                            maps["employee_code_id"][int(row["employee_code_id"])],
                            maps["manufacturer_id"][int(row["manufacturer_id"])],
                            maps["state_id"][int(row["state_id"])],
                            date_map[disbursal.isoformat()],
                            date_map[dob.isoformat()] if dob else None,
                            band_map[band],
                            clean(row["disbursed_amount"]),
                            clean(row["asset_cost"]),
                            clean(row["ltv"]),
                            clean(row["employment_type"]),
                            clean(row["perform_cns_score"]),
                        ]

                        record.extend(
                            clean(row[col]) for col in [
                                "mobile_no_avl_flag", "aadhar_flag",
                                "pan_flag", "voter_id_flag",
                                "driving_flag", "passport_flag",
                            ]
                        )
                        record.extend(clean(row[col]) for col in source_columns[:-1])
                        record.extend([
                            duration_months(row["average_acct_age"]),
                            duration_months(row["credit_history_length"]),
                            clean(row["no_of_inquiries"]),
                            clean(row.get("loan_default")),
                        ])

                        records.append(tuple(record))

                    self.conn.executemany(sql, records)
                    logger.info("Loaded %s records from %s", len(records), label)

            logger.info("Database loading completed successfully.")

        except Exception:
            self.conn.rollback()
            raise


if __name__ == "__main__":
    loader = DatabaseLoader()
    try:
        loader.load()
    finally:
        loader.close()
