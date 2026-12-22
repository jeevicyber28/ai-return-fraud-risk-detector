"""Feature engineering module with strictly pre-request behavioral features (no target leakage)."""

from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "order_amount",
    "days_since_delivery",
    "prior_orders_count",
    "prior_returns_count",
    "account_age_days",
    "prior_avg_order_value",
    "days_since_last_return",
    "prior_return_rate",
    "amount_to_avg_ratio",
    "shipping_address_mismatch",
    "receipt_provided",
    "is_weekend_return",
    "multiple_accounts_same_device",
    "is_high_value_electronics_or_luxury",
    "is_new_account",
    "is_late_return",
    "is_rapid_repeat_return",
]

CATEGORICAL_FEATURES = [
    "product_category",
    "return_reason",
    "payment_method",
    "item_condition_claim",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic pre-request behavioral features from validated return data."""
    if df.empty:
        return pd.DataFrame(columns=ALL_MODEL_FEATURES)

    out = df.copy()

    prior_orders = out["prior_orders_count"].clip(lower=1)
    out["prior_return_rate"] = (out["prior_returns_count"] / prior_orders).clip(0.0, 1.0)

    baseline_aov = out["prior_avg_order_value"].clip(lower=25.0)
    out["amount_to_avg_ratio"] = (out["order_amount"] / baseline_aov).clip(0.0, 25.0)

    out["is_high_value_electronics_or_luxury"] = (
        out["product_category"].isin(["Electronics", "Luxury & Watches"])
        & (out["order_amount"] >= 450.0)
    ).astype(int)

    out["is_new_account"] = (out["account_age_days"] < 45).astype(int)
    out["is_late_return"] = (out["days_since_delivery"] > 25).astype(int)
    out["is_rapid_repeat_return"] = (out["days_since_last_return"] < 7).astype(int)

    return out[ALL_MODEL_FEATURES]
