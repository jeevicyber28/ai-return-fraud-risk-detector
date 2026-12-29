"""Model-grounded explainability and real-time single-request risk scoring."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.config import LOW_RISK_MAX, MEDIUM_RISK_MAX
from src.features import ALL_MODEL_FEATURES, engineer_features

FEATURE_LABELS = {
    "order_amount": "Order amount",
    "days_since_delivery": "Days since delivery",
    "prior_orders_count": "Prior orders count",
    "prior_returns_count": "Prior returns count",
    "account_age_days": "Account age (days)",
    "prior_avg_order_value": "Historical avg order value",
    "days_since_last_return": "Days since last return",
    "prior_return_rate": "Customer prior return rate",
    "amount_to_avg_ratio": "Order value vs historical average",
    "shipping_address_mismatch": "Shipping address mismatch",
    "receipt_provided": "Original receipt provided",
    "is_weekend_return": "Weekend return timing",
    "multiple_accounts_same_device": "Multiple accounts on same device",
    "is_high_value_electronics_or_luxury": "High-value Electronics / Luxury item",
    "is_new_account": "Newly created account (<45 days)",
    "is_late_return": "Late return window (>25 days)",
    "is_rapid_repeat_return": "Rapid repeat return (<7 days)",
    "product_category": "Product category",
    "return_reason": "Return reason",
    "payment_method": "Payment method",
    "item_condition_claim": "Claimed item condition",
}


def classify_risk_tier(probability: float) -> str:
    if isinstance(probability, bool) or not math.isfinite(probability):
        raise ValueError("probability must be a finite number.")
    if probability < LOW_RISK_MAX:
        return "Low"
    if probability < MEDIUM_RISK_MAX:
        return "Medium"
    return "High"


def _format_value(feature: str, val: Any) -> str:
    if pd.isna(val):
        return "N/A"
    if feature in (
        "shipping_address_mismatch",
        "receipt_provided",
        "is_weekend_return",
        "multiple_accounts_same_device",
        "is_high_value_electronics_or_luxury",
        "is_new_account",
        "is_late_return",
        "is_rapid_repeat_return",
    ):
        return "Yes" if int(val) == 1 else "No"
    if feature == "prior_return_rate":
        return f"{float(val) * 100:.1f}%"
    if feature == "amount_to_avg_ratio":
        return f"{float(val):.2f}x"
    if feature in ("order_amount", "prior_avg_order_value"):
        return f"${float(val):,.2f}"
    return str(val)


def score_and_explain_request(
    record: dict[str, Any],
    model_bundle: dict[str, Any],
    top_k: int = 5,
) -> dict[str, Any]:
    """Score a validated return request and compute per-feature probability contributions."""
    top_k = max(1, int(top_k))
    pipeline = model_bundle["pipeline"]
    baseline = model_bundle["baseline_reference"]

    raw_df = pd.DataFrame([record])
    feat_df = engineer_features(raw_df)
    base_prob = float(pipeline.predict_proba(feat_df)[0, 1])

    perturbed_rows: list[dict[str, Any]] = []
    row_dict = feat_df.iloc[0].to_dict()
    for col in ALL_MODEL_FEATURES:
        clone = dict(row_dict)
        clone[col] = baseline[col]
        perturbed_rows.append(clone)

    perturbed_df = pd.DataFrame(perturbed_rows, columns=ALL_MODEL_FEATURES)
    perturbed_probs = pipeline.predict_proba(perturbed_df)[:, 1]

    contributions: list[dict[str, Any]] = []
    for idx, col in enumerate(ALL_MODEL_FEATURES):
        delta = base_prob - float(perturbed_probs[idx])
        contributions.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": _format_value(col, row_dict[col]),
                "impact": round(delta, 4),
                "direction": "Increases Risk" if delta > 0.002 else ("Reduces Risk" if delta < -0.002 else "Neutral"),
            }
        )

    contributions_sorted = sorted(
        contributions, key=lambda c: abs(c["impact"]), reverse=True
    )

    risk_drivers = [c for c in contributions_sorted if c["impact"] > 0.005][:top_k]
    if not risk_drivers:
        risk_drivers = contributions_sorted[:3]

    top_reason_text = "; ".join(
        f"{d['label']} ({d['value']}, {d['impact']:+.1%})" for d in risk_drivers[:3]
    )

    return {
        "fraud_probability": round(base_prob, 4),
        "risk_level": classify_risk_tier(base_prob),
        "top_risk_factors": top_reason_text,
        "contributions": contributions_sorted,
        "top_drivers": risk_drivers,
    }


def batch_score_dataframe(
    df: pd.DataFrame,
    model_bundle: dict[str, Any],
) -> pd.DataFrame:
    """Score a DataFrame of return records efficiently and attach risk tiers + summary drivers."""
    scored = df.copy()
    if df.empty:
        scored["fraud_probability"] = pd.Series(dtype=float)
        scored["risk_level"] = pd.Series(dtype=str)
        scored["top_risk_factors"] = pd.Series(dtype=str)
        return scored

    pipeline = model_bundle["pipeline"]
    feat_df = engineer_features(df)
    probs = pipeline.predict_proba(feat_df)[:, 1]

    scored["fraud_probability"] = [round(float(p), 4) for p in probs]
    scored["risk_level"] = [classify_risk_tier(float(p)) for p in probs]

    reasons = []
    for _, row in feat_df.iterrows():
        flags = []
        if row["multiple_accounts_same_device"] == 1:
            flags.append("Shared device multi-account")
        if row["shipping_address_mismatch"] == 1:
            flags.append("Address mismatch")
        if row["prior_return_rate"] >= 0.45:
            flags.append(f"High return rate ({row['prior_return_rate']:.0%})")
        if row["receipt_provided"] == 0:
            flags.append("No receipt")
        if row["item_condition_claim"] == "Empty Box / Missing Parts":
            flags.append("Empty box / missing parts")
        if row["is_new_account"] == 1:
            flags.append("New account (<45d)")
        if row["amount_to_avg_ratio"] >= 2.5:
            flags.append(f"Order {row['amount_to_avg_ratio']:.1f}x avg")
        reasons.append("; ".join(flags[:3]) if flags else "Standard behavioral profile")

    scored["top_risk_factors"] = reasons
    return scored
