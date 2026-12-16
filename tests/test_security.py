"""Unit tests for defensive security utilities, validation, PII masking, and password hashing."""

from src.security import (
    hash_password,
    mask_email,
    mask_identifier,
    pseudonymize_pii,
    sanitize_csv_cell,
    validate_return_request,
    validate_review_update,
    verify_password,
)


def test_password_hashing_and_verification():
    hashed = hash_password("StrongPass@2026")
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("StrongPass@2026", hashed) is True
    assert verify_password("WrongPass@2026", hashed) is False


def test_pii_masking_and_pseudonymization():
    assert mask_email("jeevicyber28@gmail.com") == "j**********8@gmail.com"
    assert mask_identifier("CUST-10459") == "******0459"
    assert mask_identifier("ab") == "***"
    assert mask_identifier("1234") == "****"
    p1 = pseudonymize_pii("User@Example.com")
    p2 = pseudonymize_pii("user@example.com")
    assert p1 == p2
    assert p1.startswith("PSEUDO-")


def test_csv_formula_injection_neutralization():
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    assert sanitize_csv_cell("Normal text") == "Normal text"


def test_validate_return_request_valid_and_invalid():
    valid_payload = {
        "order_id": "ORD-9001",
        "customer_id": "CUST-501",
        "customer_email": "alice@example.com",
        "product_category": "Electronics",
        "return_reason": "Defective / Not Working",
        "payment_method": "Credit Card",
        "item_condition_claim": "Opened - Like New",
        "order_amount": 499.99,
        "days_since_delivery": 5,
        "prior_orders_count": 6,
        "prior_returns_count": 1,
        "account_age_days": 320,
        "prior_avg_order_value": 210.0,
        "days_since_last_return": 90,
        "shipping_address_mismatch": False,
        "receipt_provided": True,
        "is_weekend_return": False,
        "multiple_accounts_same_device": False,
    }
    res = validate_return_request(valid_payload)
    assert res.is_valid is True
    assert res.cleaned["customer_email_masked"] == "a***e@example.com"

    bad_payload = dict(valid_payload)
    bad_payload["customer_email"] = "not-an-email"
    bad_payload["prior_returns_count"] = 10
    bad_payload["prior_orders_count"] = 2
    bad_res = validate_return_request(bad_payload)
    assert bad_res.is_valid is False
    assert len(bad_res.errors) >= 2


def test_validate_review_update():
    ok, status, notes = validate_review_update("Approved", "Verified receipt\x00OK")
    assert ok is True
    assert status == "Approved"
    assert "\x00" not in notes

    bad_ok, _, _ = validate_review_update("HackStatus", "test")
    assert bad_ok is False
