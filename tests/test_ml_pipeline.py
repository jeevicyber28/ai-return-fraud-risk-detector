"""End-to-end tests for dataset generation, leakage-free ML training, and explainability."""

from pathlib import Path

from src.data_generator import save_sample_dataset
from src.explainer import score_and_explain_request
from src.ml_pipeline import load_model_bundle, train_and_evaluate


def test_ml_training_evaluation_and_explanation(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    save_sample_dataset(output_path=csv_path, n_records=600, seed=42)
    metrics = train_and_evaluate(
        dataset_path=csv_path,
        model_path=model_path,
        metrics_path=metrics_path,
        test_fraction=0.20,
    )

    assert metrics["train_rows"] == 480
    assert metrics["test_rows"] == 120
    held = metrics["held_out_metrics"]
    assert 0.0 <= held["precision"] <= 1.0
    assert 0.0 <= held["recall"] <= 1.0
    assert 0.0 <= held["f1_score"] <= 1.0
    assert held["roc_auc"] > 0.60

    bundle = load_model_bundle(model_path=model_path)
    risky_request = {
        "order_id": "ORD-HIGH-1",
        "customer_id": "CUST-HIGH-1",
        "customer_email_masked": "r***y@example.com",
        "customer_email_hash": "PSEUDO-ABCDEF123456",
        "product_category": "Electronics",
        "return_reason": "Missing Accessories",
        "payment_method": "Cash on Delivery",
        "item_condition_claim": "Empty Box / Missing Parts",
        "order_amount": 1150.0,
        "days_since_delivery": 32,
        "prior_orders_count": 4,
        "prior_returns_count": 3,
        "account_age_days": 15,
        "prior_avg_order_value": 120.0,
        "days_since_last_return": 3,
        "shipping_address_mismatch": 1,
        "receipt_provided": 0,
        "is_weekend_return": 1,
        "multiple_accounts_same_device": 1,
    }
    low_request = {
        "order_id": "ORD-LOW-1",
        "customer_id": "CUST-LOW-1",
        "customer_email_masked": "l***w@example.com",
        "customer_email_hash": "PSEUDO-654321FEDCBA",
        "product_category": "Home & Kitchen",
        "return_reason": "Size / Fit Issue",
        "payment_method": "Credit Card",
        "item_condition_claim": "Unopened / Sealed",
        "order_amount": 55.0,
        "days_since_delivery": 4,
        "prior_orders_count": 20,
        "prior_returns_count": 1,
        "account_age_days": 850,
        "prior_avg_order_value": 85.0,
        "days_since_last_return": 240,
        "shipping_address_mismatch": 0,
        "receipt_provided": 1,
        "is_weekend_return": 0,
        "multiple_accounts_same_device": 0,
    }

    high_exp = score_and_explain_request(risky_request, bundle)
    low_exp = score_and_explain_request(low_request, bundle)

    assert high_exp["fraud_probability"] > low_exp["fraud_probability"]
    assert high_exp["risk_level"] in ("Medium", "High")
    assert len(high_exp["contributions"]) > 5
