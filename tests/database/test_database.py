
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "processed" / "credit_risk.db"


@pytest.fixture
def db():
    assert DB_PATH.exists(), f"Database not found: {DB_PATH}"

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    yield conn

    conn.rollback()
    conn.close()


def test_required_tables_exist(db):
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    required = {
        "fact_loans",
        "dim_branch",
        "dim_dealer",
        "dim_employee",
        "dim_manufacturer",
        "dim_state",
        "dim_date",
        "dim_bureau_band",
        "model_scores",
        "policy_runs",
        "audit_log",
    }

    assert required.issubset(tables)


def test_dataset_split_distribution(db):
    rows = dict(
        db.execute("""
            SELECT dataset_split, COUNT(*)
            FROM fact_loans
            GROUP BY dataset_split
        """)
    )

    assert rows["train"] == 233154
    assert rows["test"] == 112391


def test_database_has_no_foreign_key_errors(db):
    violations = db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    assert violations == []


def test_required_indexes_exist(db):
    indexes = {
        row[1]
        for row in db.execute(
            "PRAGMA index_list(fact_loans)"
        )
    }

    expected = {
        "idx_fact_disbursal_date",
        "idx_fact_branch",
        "idx_fact_dealer",
        "idx_fact_bureau_band",
        "idx_fact_default",
    }

    assert expected.issubset(indexes)


def test_fact_loan_values_are_valid(db):
    invalid = db.execute("""
        SELECT COUNT(*)
        FROM fact_loans
        WHERE disbursed_amount < 0
           OR asset_cost <= 0
           OR ltv < 0
           OR ltv > 100
    """).fetchone()[0]

    assert invalid == 0


def test_training_and_test_targets(db):
    invalid_train = db.execute("""
        SELECT COUNT(*)
        FROM fact_loans
        WHERE dataset_split = 'train'
          AND loan_default IS NULL
    """).fetchone()[0]

    invalid_test = db.execute("""
        SELECT COUNT(*)
        FROM fact_loans
        WHERE dataset_split = 'test'
          AND loan_default IS NOT NULL
    """).fetchone()[0]

    assert invalid_train == 0
    assert invalid_test == 0


def test_audit_trigger_exists(db):
    trigger = db.execute("""
        SELECT COUNT(*)
        FROM sqlite_master
        WHERE type = 'trigger'
          AND name = 'trg_fact_loans_update_audit'
    """).fetchone()[0]

    assert trigger == 1


def test_audit_trigger_records_update(db):
    loan_id = db.execute(
        "SELECT loan_id FROM fact_loans LIMIT 1"
    ).fetchone()[0]

    db.execute("""
        UPDATE fact_loans
        SET disbursed_amount = disbursed_amount + 1
        WHERE loan_id = ?
    """, (loan_id,))

    count = db.execute("""
        SELECT COUNT(*)
        FROM audit_log
        WHERE table_name = 'fact_loans'
          AND record_id = ?
          AND operation = 'UPDATE'
    """, (loan_id,)).fetchone()[0]

    assert count >= 1
