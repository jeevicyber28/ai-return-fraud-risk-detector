"""Tests for CSV/Markdown report exports and end-to-end bootstrap logic."""

import csv
import io

from src.reporting import generate_csv_export, generate_markdown_report


def test_generate_csv_export_neutralizes_formula_injection():
    records = [
        {
            "order_id": "ORD-100",
            "customer_id": "CUST-100",
            "customer_email_masked": "a***e@example.com",
            "request_timestamp": "2026-12-01 12:00:00",
            "product_category": "Electronics",
            "return_reason": "Defective / Not Working",
            "payment_method": "Credit Card",
            "item_condition_claim": "Opened - Like New",
            "order_amount": 320.0,
            "fraud_probability": 0.78,
            "risk_level": "High",
            "review_status": "Pending Review",
            "top_risk_factors": "=HYPERLINK(\"http://evil.example\")",
            "reviewed_by": "",
            "reviewed_at": "",
        }
    ]
    csv_bytes = generate_csv_export(records)
    decoded = csv_bytes.decode("utf-8")
    reader = list(csv.DictReader(io.StringIO(decoded)))
    assert len(reader) == 1
    assert reader[0]["top_risk_factors"].startswith("'=")


def test_generate_markdown_report_contains_metrics():
    records = [
        {
            "order_id": "ORD-200",
            "customer_id": "CUST-200",
            "product_category": "Luxury & Watches",
            "order_amount": 1200.0,
            "fraud_probability": 0.88,
            "risk_level": "High",
            "review_status": "Pending Review",
            "top_risk_factors": "Shared device",
        }
    ]
    metrics = {
        "selected_model": "HistGradientBoosting",
        "held_out_metrics": {
            "precision": 0.81,
            "recall": 0.76,
            "f1_score": 0.78,
            "roc_auc": 0.87,
            "pr_auc": 0.80,
            "confusion_matrix": {"tn": 350, "fp": 20, "fn": 25, "tp": 85},
        },
        "financial_cost_analysis": {
            "prevented_fraud_loss": 15000.0,
            "total_false_positive_cost": 360.0,
            "total_false_negative_loss": 4200.0,
            "net_savings": 14640.0,
        },
    }
    md = generate_markdown_report(records, metrics)
    assert "HistGradientBoosting" in md
    assert "ORD-200" in md
    assert "0.7800" in md
