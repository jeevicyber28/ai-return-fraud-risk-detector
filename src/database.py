"""SQLite persistence with pseudonymous identifiers and an append-only review audit trail."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from src.config import DATA_DIR, REVIEW_STATUSES
from src.security import hash_password, pseudonymize_id, sanitize_text, verify_password


class FraudDatabase:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DATA_DIR / "return_fraud.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._session() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'analyst')),
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS returns (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    customer_email_masked TEXT NOT NULL DEFAULT '***',
                    customer_email_hash TEXT NOT NULL DEFAULT '',
                    request_timestamp TEXT NOT NULL,
                    product_category TEXT NOT NULL,
                    return_reason TEXT NOT NULL,
                    payment_method TEXT NOT NULL,
                    item_condition_claim TEXT NOT NULL,
                    order_amount REAL NOT NULL,
                    days_since_delivery INTEGER NOT NULL,
                    prior_orders_count INTEGER NOT NULL,
                    prior_returns_count INTEGER NOT NULL,
                    account_age_days INTEGER NOT NULL,
                    prior_avg_order_value REAL NOT NULL,
                    days_since_last_return INTEGER NOT NULL,
                    shipping_address_mismatch INTEGER NOT NULL,
                    receipt_provided INTEGER NOT NULL,
                    is_weekend_return INTEGER NOT NULL,
                    multiple_accounts_same_device INTEGER NOT NULL,
                    fraud_probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    top_risk_factors TEXT NOT NULL DEFAULT '',
                    review_status TEXT NOT NULL DEFAULT 'Pending Review',
                    reviewer_notes TEXT NOT NULL DEFAULT '',
                    reviewed_by TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT NOT NULL DEFAULT '',
                    actual_label INTEGER,
                    source TEXT NOT NULL DEFAULT 'live'
                );
                CREATE INDEX IF NOT EXISTS idx_returns_customer ON returns(customer_id);
                CREATE INDEX IF NOT EXISTS idx_returns_risk_status ON returns(risk_level, review_status);
                CREATE INDEX IF NOT EXISTS idx_returns_timestamp ON returns(request_timestamp);
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    order_id TEXT NOT NULL DEFAULT '',
                    details TEXT NOT NULL DEFAULT ''
                );
            """)

    def user_count(self) -> int:
        with self._session() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def create_user(self, username: str, password: str, role: str = "admin", full_name: str = "Risk Administrator") -> None:
        if not isinstance(username, str):
            raise ValueError("Username must be a string.")
        username = username.strip().lower()
        if not username or len(username) > 40 or not username.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Username must contain only letters, numbers, underscores, or hyphens.")
        if role not in ("admin", "analyst"):
            raise ValueError("Role must be admin or analyst.")
        password_hash = hash_password(password)
        with self._session() as conn:
            conn.execute("INSERT INTO users(username, full_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                         (username, sanitize_text(full_name, 80) or username, role, password_hash, _now()))

    def authenticate_user(self, username: str | None, password: str | None) -> dict[str, str] | None:
        clean_user = username.strip().lower() if isinstance(username, str) else ""
        if not clean_user or not isinstance(password, str):
            self.log_audit(clean_user or "unknown", "LOGIN_FAILED", None, "Authentication rejected")
            return None
        with self._session() as conn:
            row = conn.execute("SELECT username, full_name, role, password_hash FROM users WHERE username=?",
                               (clean_user,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            self.log_audit(clean_user, "LOGIN_FAILED", None, "Authentication rejected")
            return None
        return {"username": row["username"], "full_name": row["full_name"], "role": row["role"]}

    @staticmethod
    def _clean_record(record: dict[str, Any], synthetic: bool = False) -> dict[str, Any]:
        row = dict(record)
        if synthetic:
            row["order_id"] = pseudonymize_id(str(row.get("order_id", "")), "ORD")
            row["customer_id"] = pseudonymize_id(str(row.get("customer_id", "")), "CUS")
            if "is_fraud" in row:
                row["actual_label"] = int(row["is_fraud"])
        permitted = {
            "order_id", "customer_id", "customer_email_masked", "customer_email_hash",
            "request_timestamp", "product_category", "return_reason", "payment_method",
            "item_condition_claim", "order_amount", "days_since_delivery", "prior_orders_count",
            "prior_returns_count", "account_age_days", "prior_avg_order_value",
            "days_since_last_return", "shipping_address_mismatch", "receipt_provided",
            "is_weekend_return", "multiple_accounts_same_device", "fraud_probability",
            "risk_level", "top_risk_factors", "review_status", "reviewer_notes",
            "reviewed_by", "reviewed_at", "actual_label", "source",
        }
        out = {key: row[key] for key in permitted if key in row}
        out.setdefault("customer_email_masked", "***")
        out.setdefault("customer_email_hash", "")
        out.setdefault("request_timestamp", _now())
        out.setdefault("top_risk_factors", "")
        out.setdefault("review_status", "Pending Review")
        out.setdefault("reviewer_notes", "")
        out.setdefault("reviewed_by", "")
        out.setdefault("reviewed_at", "")
        out.setdefault("source", "synthetic_sample" if synthetic else "live")
        return out

    def upsert_return_request(self, record: dict[str, Any]) -> None:
        row = self._clean_record(record)
        if not re.fullmatch(r"ORD-[A-F0-9]{12}", str(row.get("order_id", ""))):
            row["order_id"] = pseudonymize_id(str(row.get("order_id", "")), "ORD")
        if not re.fullmatch(r"CUS-[A-F0-9]{12}", str(row.get("customer_id", ""))):
            row["customer_id"] = pseudonymize_id(str(row.get("customer_id", "")), "CUS")
        columns = list(row)
        placeholders = ",".join("?" for _ in columns)
        updates = ",".join(f"{c}=excluded.{c}" for c in columns if c != "order_id")
        with self._session() as conn:
            conn.execute(f"INSERT INTO returns ({','.join(columns)}) VALUES ({placeholders}) ON CONFLICT(order_id) DO UPDATE SET {updates}",
                         [row[c] for c in columns])

    def bulk_insert_if_empty(self, records: Iterable[dict[str, Any]]) -> int:
        rows = [self._clean_record(item, synthetic=True) for item in records]
        if not rows:
            return 0
        columns = list(rows[0])
        inserted = 0
        with self._session() as conn:
            if conn.execute("SELECT 1 FROM returns LIMIT 1").fetchone():
                return 0
            sql = f"INSERT OR IGNORE INTO returns ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})"
            for row in rows:
                cur = conn.execute(sql, [row.get(c) for c in columns])
                inserted += cur.rowcount
        return inserted

    def fetch_all_returns(self) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute("SELECT * FROM returns ORDER BY request_timestamp DESC, order_id DESC").fetchall()
        return [dict(row) for row in rows]

    def fetch_customer_history(self, customer_id: str) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute("SELECT * FROM returns WHERE customer_id=? ORDER BY request_timestamp DESC",
                                (customer_id,)).fetchall()
        return [dict(row) for row in rows]

    def fetch_flagged_returns(self, risk_levels: tuple[str, ...] = ("High", "Medium"),
                              status_filter: str = "All") -> list[dict[str, Any]]:
        if not risk_levels:
            return []
        marks = ",".join("?" for _ in risk_levels)
        query = f"SELECT * FROM returns WHERE risk_level IN ({marks})"
        params: list[Any] = list(risk_levels)
        if status_filter != "All":
            query += " AND review_status=?"
            params.append(status_filter)
        query += " ORDER BY fraud_probability DESC, request_timestamp DESC"
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_review_decision(self, order_id: str, new_status: str, reviewer: str, notes: str) -> bool:
        if new_status not in REVIEW_STATUSES:
            return False
        clean_notes = sanitize_text(notes, 400)
        now = _now()
        with self._session() as conn:
            cur = conn.execute("UPDATE returns SET review_status=?, reviewer_notes=?, reviewed_by=?, reviewed_at=? WHERE order_id=?",
                               (new_status, clean_notes, reviewer, now, order_id))
            if not cur.rowcount:
                return False
        self.log_audit(reviewer, "REVIEW_DECISION_UPDATED", order_id, f"Status changed to {new_status}; note: {clean_notes}")
        return True

    def log_audit(self, actor: str, action: str, order_id: str | None, details: str) -> None:
        safe_order_id = sanitize_text(order_id or "", 80)
        if safe_order_id and not re.fullmatch(r"ORD-[A-F0-9]{12}", safe_order_id):
            safe_order_id = pseudonymize_id(safe_order_id, "ORD")
        with self._session() as conn:
            conn.execute("INSERT INTO audit_logs(event_timestamp, actor, action, order_id, details) VALUES (?, ?, ?, ?, ?)",
                         (_now(), sanitize_text(actor, 80), sanitize_text(action, 80), safe_order_id, sanitize_text(details, 500)))

    def fetch_audit_logs(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute("SELECT event_timestamp, actor, action, order_id, details FROM audit_logs ORDER BY id DESC LIMIT ?",
                                (max(1, min(int(limit), 1000)),)).fetchall()
        return [dict(row) for row in rows]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
