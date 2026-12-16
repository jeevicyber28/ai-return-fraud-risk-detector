"""Integration tests for SQLite persistence, authentication, and audit trail."""

from pathlib import Path

from src.database import FraudDatabase
from src.security import pseudonymize_id


def test_database_auth_upsert_and_review(tmp_path: Path):
    db = FraudDatabase(db_path=tmp_path / "test_fraud.db")

    # Accounts are created explicitly; the app never ships with a default password.
    db.create_user("admin", "Admin@Risk2026", role="admin", full_name="Demo Admin")
    admin = db.authenticate_user("admin", "Admin@Risk2026")
    assert admin is not None
    assert admin["role"] == "admin"

    assert db.authenticate_user("admin", "wrong-pass") is None

    record = {
        "order_id": pseudonymize_id("ORD-TEST-1", "ORD"),
        "customer_id": pseudonymize_id("CUST-TEST-1", "CUS"),
        "customer_email_masked": "t**t@example.com",
        "customer_email_hash": "PSEUDO-1234567890AB",
        "request_timestamp": "2026-12-01 10:00:00",
        "product_category": "Electronics",
        "return_reason": "Missing Accessories",
        "payment_method": "Cash on Delivery",
        "item_condition_claim": "Empty Box / Missing Parts",
        "order_amount": 950.0,
        "days_since_delivery": 20,
        "prior_orders_count": 3,
        "prior_returns_count": 2,
        "account_age_days": 25,
        "prior_avg_order_value": 150.0,
        "days_since_last_return": 5,
        "shipping_address_mismatch": 1,
        "receipt_provided": 0,
        "is_weekend_return": 1,
        "multiple_accounts_same_device": 1,
        "fraud_probability": 0.86,
        "risk_level": "High",
        "top_risk_factors": "Shared device multi-account",
        "review_status": "Pending Review",
    }
    db.upsert_return_request(record)

    flagged = db.fetch_flagged_returns(("High",), status_filter="Pending Review")
    assert len(flagged) == 1
    safe_order_id = record["order_id"]
    assert flagged[0]["order_id"] == safe_order_id

    updated = db.update_review_decision(
        safe_order_id, "Rejected (Fraud Confirmed)", "admin", "Confirmed empty box weight discrepancy"
    )
    assert updated is True

    logs = db.fetch_audit_logs(limit=10)
    actions = [entry["action"] for entry in logs]
    assert "REVIEW_DECISION_UPDATED" in actions
    assert "LOGIN_FAILED" in actions


def test_database_closes_sqlite_handles_cleanly(tmp_path: Path):
    db_file = tmp_path / "cleanup.db"
    db = FraudDatabase(db_path=db_file)
    db.create_user("analyst1", "Analyst@Pass2026", role="analyst")
    assert db.user_count() == 1
    db_file.unlink()
    assert not db_file.exists()
