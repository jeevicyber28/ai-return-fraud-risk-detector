"""Unit tests for feature engineering edge cases and explainer formatting/bounds."""

import pandas as pd

from src.explainer import _format_value, score_and_explain_request
from src.features import ALL_MODEL_FEATURES, engineer_features


class _DummyPipeline:
    def predict_proba(self, df: pd.DataFrame):
        import numpy as np

        probs = np.full(len(df), 0.72)
        return np.column_stack([1.0 - probs, probs])


def test_engineer_features_handles_empty_dataframe():
    empty = pd.DataFrame()
    out = engineer_features(empty)
    assert out.empty
    assert list(out.columns) == ALL_MODEL_FEATURES


def test_format_value_handles_none_and_nan():
    assert _format_value("order_amount", None) == "N/A"
    assert _format_value("prior_return_rate", float("nan")) == "N/A"
    assert _format_value("is_new_account", 1) == "Yes"
    assert _format_value("order_amount", 250.5) == "$250.50"


def test_score_and_explain_clamps_top_k_minimum():
    sample = {
        "order_amount": 500.0,
        "days_since_delivery": 30,
        "prior_orders_count": 2,
        "prior_returns_count": 1,
        "account_age_days": 15,
        "prior_avg_order_value": 100.0,
        "days_since_last_return": 3,
        "shipping_address_mismatch": 1,
        "receipt_provided": 0,
        "is_weekend_return": 1,
        "multiple_accounts_same_device": 1,
        "product_category": "Electronics",
        "return_reason": "Defective / Not Working",
        "payment_method": "Credit Card",
        "item_condition_claim": "Opened - Like New",
    }
    baseline = engineer_features(pd.DataFrame([sample])).iloc[0].to_dict()
    res = score_and_explain_request(
        sample,
        {"pipeline": _DummyPipeline(), "baseline_reference": baseline},
        top_k=0,
    )
    assert len(res["top_drivers"]) >= 1
