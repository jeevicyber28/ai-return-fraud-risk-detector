"""Defensive input validation, pseudonymization, authentication and export safety."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from dataclasses import dataclass
from typing import Any

from src.config import DATA_DIR, ITEM_CONDITIONS, PAYMENT_METHODS, PRODUCT_CATEGORIES, RETURN_REASONS, REVIEW_STATUSES

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,16}$")
ID_REGEX = re.compile(r"^[A-Za-z0-9_-]{3,40}$")
DANGEROUS_CSV_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
PBKDF2_ITERATIONS = 310_000
MIN_PBKDF2_ITERATIONS = 10_000
MAX_PBKDF2_ITERATIONS = 2_000_000


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    errors: list[str]
    cleaned: dict[str, Any]


def hash_password(password: str, salt: bytes | None = None) -> str:
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Use a password with at least 12 characters.")
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt_bytes, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        if not isinstance(password, str) or not isinstance(stored_hash, str):
            return False
        scheme, iterations_str, salt_hex, digest_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iterations_str)
        if not (MIN_PBKDF2_ITERATIONS <= iterations <= MAX_PBKDF2_ITERATIONS):
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), iterations)
        return hmac.compare_digest(candidate, bytes.fromhex(digest_hex))
    except (ValueError, TypeError, AttributeError):
        return False


def _pepper() -> bytes:
    configured = os.environ.get("RETURN_FRAUD_PII_PEPPER")
    if configured:
        return configured.encode("utf-8")
    # Local development gets a persistent random key; deployments should inject a secret.
    key_file = DATA_DIR / ".pii_pepper"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with key_file.open("x", encoding="utf-8") as handle:
            handle.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    return key_file.read_text(encoding="utf-8").strip().encode("utf-8")


def pseudonymize_pii(value: str) -> str:
    digest = hmac.new(_pepper(), value.strip().lower().encode("utf-8"), hashlib.sha256).hexdigest()
    return f"PSEUDO-{digest.upper()}"


def pseudonymize_id(value: str, kind: str) -> str:
    """Produce a stable, non-reversible display reference instead of persisting raw IDs."""
    token = value.strip().upper()
    prefix = re.escape(kind.upper())
    if re.fullmatch(rf"{prefix}-[A-F0-9]{{12}}", token):
        return token
    return f"{kind.upper()}-{pseudonymize_pii(value)[7:19]}"


def mask_email(email: str) -> str:
    if not isinstance(email, str) or "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    if len(local) <= 2:
        masked_local = local[:1] + "*" * max(1, len(local) - 1)
    else:
        masked_local = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked_local}@{domain}"


def mask_identifier(identifier: str, visible_tail: int = 4) -> str:
    if not isinstance(identifier, str):
        return "***"
    cleaned = identifier.strip()
    if visible_tail <= 0 or len(cleaned) <= visible_tail:
        return "*" * max(3, len(cleaned))
    return "*" * max(3, len(cleaned) - visible_tail) + cleaned[-visible_tail:]


def sanitize_text(value: str, max_len: int = 240) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", value)
    return re.sub(r"\s+", " ", cleaned).strip()[:max_len]


def sanitize_csv_cell(value: Any) -> Any:
    if isinstance(value, str):
        stripped_leading = value.lstrip(" ")
        if value.startswith(DANGEROUS_CSV_PREFIXES) or stripped_leading.startswith(DANGEROUS_CSV_PREFIXES):
            return "'" + value
    return value


def _as_bool(value: Any, field: str, errors: list[str]) -> int:
    if isinstance(value, bool):
        return int(value)
    if value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return int(value.lower() == "true")
    errors.append(f"{field} must be true or false.")
    return 0


def validate_return_request(payload: dict[str, Any]) -> ValidationResult:
    errors: list[str] = []
    order_id = sanitize_text(str(payload.get("order_id", "")), 40)
    customer_id = sanitize_text(str(payload.get("customer_id", "")), 40)
    email = sanitize_text(str(payload.get("customer_email", "")), 200)
    if not ID_REGEX.fullmatch(order_id):
        errors.append("Order ID must be 3–40 letters, numbers, underscores, or hyphens.")
    if not ID_REGEX.fullmatch(customer_id):
        errors.append("Customer ID must be 3–40 letters, numbers, underscores, or hyphens.")
    if not EMAIL_REGEX.fullmatch(email):
        errors.append("Enter a valid email address.")

    categorical = {
        "product_category": (PRODUCT_CATEGORIES, "Product category"),
        "return_reason": (RETURN_REASONS, "Return reason"),
        "payment_method": (PAYMENT_METHODS, "Payment method"),
        "item_condition_claim": (ITEM_CONDITIONS, "Item condition"),
    }
    cleaned: dict[str, Any] = {}
    for field, (allowed, label) in categorical.items():
        value = sanitize_text(str(payload.get(field, "")), 80)
        if value not in allowed:
            errors.append(f"Select a valid {label.lower()}.")
        cleaned[field] = value

    def numeric(field: str, minimum: float, maximum: float, integer: bool = False) -> float | int:
        try:
            raw = payload.get(field)
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
            if not (minimum <= value <= maximum):
                raise ValueError
            if integer and not value.is_integer():
                raise ValueError
            return int(value) if integer else round(value, 2)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"{field.replace('_', ' ').capitalize()} must be between {minimum:g} and {maximum:g}.")
            return int(minimum) if integer else minimum

    cleaned.update({
        "order_amount": numeric("order_amount", 1, 250000),
        "days_since_delivery": numeric("days_since_delivery", 0, 365, True),
        "prior_orders_count": numeric("prior_orders_count", 0, 5000, True),
        "prior_returns_count": numeric("prior_returns_count", 0, 5000, True),
        "account_age_days": numeric("account_age_days", 0, 7300, True),
        "prior_avg_order_value": numeric("prior_avg_order_value", 0, 250000),
        "days_since_last_return": numeric("days_since_last_return", 0, 3650, True),
    })
    if cleaned["prior_returns_count"] > cleaned["prior_orders_count"]:
        errors.append("Prior returns cannot exceed prior orders.")

    for field in ("shipping_address_mismatch", "receipt_provided", "is_weekend_return", "multiple_accounts_same_device"):
        cleaned[field] = _as_bool(payload.get(field, False), field.replace("_", " "), errors)
    cleaned.update({
        # Downstream UI and persistence use pseudonyms; raw IDs and email stay in memory only.
        "order_id": pseudonymize_id(order_id, "ORD"),
        "customer_id": pseudonymize_id(customer_id, "CUS"),
        "customer_email_masked": mask_email(email),
        "customer_email_hash": pseudonymize_pii(email),
        "notes": sanitize_text(str(payload.get("notes", "")), 300),
    })
    return ValidationResult(not errors, errors, cleaned)


def validate_review_update(status: str, notes: str) -> tuple[bool, str, str]:
    clean_status = sanitize_text(status, 60)
    clean_notes = sanitize_text(notes, 400)
    if clean_status not in REVIEW_STATUSES:
        return False, clean_status, "Select a valid review status."
    return True, clean_status, clean_notes
