"""Regression tests for 2026-12-29 hardening fixes across security, reporting, explainer, and auth."""

from pathlib import Path

import pandas as pd
import pytest

from src.database import FraudDatabase
from src.explainer import batch_score_dataframe, classify_risk_tier
from src.reporting import generate_markdown_report
from src.security import mask_email, sanitize_csv_cell, verify_password


def test_csv_formula_neutralization_blocks_leading_spaces_and_newlines():
    assert sanitize_csv_cell("  =1+1") == "'  =1+1"
    assert sanitize_csv_cell("\n=CMD|'calc'") == "'\n=CMD|'calc'"
    assert sanitize_csv_cell("safe value") == "safe value"


def test_verify_password_bounds_iterations_and_mask_email_handles_none():
    assert verify_password("StrongPass@2026", "pbkdf2_sha256$10$001122$001122") is False
    assert verify_password("StrongPass@2026", "pbkdf2_sha256$99999999$001122$001122") is False
    assert verify_password(None, "pbkdf2_sha256$310000$001122$001122") is False  # type: ignore[arg-type]
    assert mask_email(None) == "***"  # type: ignore[arg-type]


def test_markdown_report_escapes_pipes_and_newlines():
    records = [
        {
            "order_id": "ORD-1",
            "customer_id": "CUS-1",
            "product_category": "Tech|Audio",
            "order_amount": 500.0,
            "fraud_probability": 0.85,
            "risk_level": "High",
            "review_status": "Pending\nReview",
            "top_risk_factors": "Flag A | Flag B",
        }
    ]
    md = generate_markdown_report(records, {})
    assert r"Tech\|Audio" in md
    assert r"Flag A \| Flag B" in md
    assert "Pending Review" in md


def test_explainer_handles_empty_batch_and_rejects_non_finite_probability():
    empty = pd.DataFrame(columns=["order_amount"])
    scored = batch_score_dataframe(empty, {"pipeline": None})
    assert scored.empty
    assert {"fraud_probability", "risk_level", "top_risk_factors"}.issubset(scored.columns)

    with pytest.raises(ValueError, match="finite"):
        classify_risk_tier(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        classify_risk_tier(True)  # type: ignore[arg-type]


def test_database_authenticate_user_guards_none_inputs(tmp_path: Path):
    db = FraudDatabase(db_path=tmp_path / "auth_guard.db")
    assert db.authenticate_user(None, "StrongPass@2026") is None
    assert db.authenticate_user("admin", None) is None
    logs = db.fetch_audit_logs(limit=5)
    assert len(logs) == 2
    assert all(entry["action"] == "LOGIN_FAILED" for entry in logs)
