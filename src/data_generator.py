"""Realistic chronological synthetic dataset generator for e-commerce return fraud detection.

Generates causal customer history features (computed strictly from events prior to each
request) and probabilistic fraud labels with overlapping legitimate edge cases so model
evaluation reflects honest generalization without data leakage.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.config import (
    ITEM_CONDITIONS,
    PAYMENT_METHODS,
    PRODUCT_CATEGORIES,
    RANDOM_SEED,
    RETURN_REASONS,
    SAMPLE_CSV_PATH,
)
from src.security import mask_email, pseudonymize_pii

CATEGORY_BASE_PRICE = {
    "Electronics": (120.0, 1450.0),
    "Fashion": (25.0, 240.0),
    "Footwear": (35.0, 280.0),
    "Beauty": (15.0, 140.0),
    "Home & Kitchen": (30.0, 420.0),
    "Luxury & Watches": (250.0, 2200.0),
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def generate_return_dataset(
    n_records: int = 2400,
    n_customers: int = 620,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Generate chronologically ordered return request records with causal history features."""
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 1, 1, 9, 0, 0)

    # Assign latent customer profiles (honest, frequent-shopper, opportunistic, organized)
    customer_profiles = []
    for idx in range(n_customers):
        cust_id = f"CUST-{10000 + idx}"
        raw_email = f"shopper{idx}@demo-retail.example"
        archetype = rng.choice(
            ["honest", "frequent_returner", "high_risk_abuser"],
            p=[0.74, 0.16, 0.10],
        )
        base_account_age = int(
            rng.integers(5, 90)
            if archetype == "high_risk_abuser"
            else rng.integers(45, 1600)
        )
        base_orders = int(
            rng.integers(0, 4)
            if archetype == "high_risk_abuser"
            else rng.integers(2, 30)
        )
        base_returns = int(
            min(base_orders, rng.binomial(max(base_orders, 1), 0.12 if archetype == "honest" else 0.45))
        )
        base_avg_val = float(rng.uniform(45.0, 320.0))
        customer_profiles.append(
            {
                "customer_id": cust_id,
                "email_masked": mask_email(raw_email),
                "email_hash": pseudonymize_pii(raw_email),
                "archetype": archetype,
                "account_age_days": base_account_age,
                "prior_orders_count": base_orders,
                "prior_returns_count": base_returns,
                "prior_avg_order_value": base_avg_val,
                "last_return_dt": None,
            }
        )

    # Generate timestamps spread across 330 days and sort strictly chronologically
    offsets_minutes = np.sort(rng.integers(0, 330 * 24 * 60, size=n_records))
    records: list[dict] = []

    for i, offset_min in enumerate(offsets_minutes):
        req_dt = start_dt + timedelta(minutes=int(offset_min))
        cust = customer_profiles[int(rng.integers(0, n_customers))]
        archetype = cust["archetype"]

        # Snapshot strictly BEFORE this request (causal history, zero leakage)
        prior_orders = cust["prior_orders_count"]
        prior_returns = cust["prior_returns_count"]
        prior_avg_val = round(cust["prior_avg_order_value"], 2)
        account_age = cust["account_age_days"] + int(offset_min // (24 * 60))

        if cust["last_return_dt"] is None:
            days_since_last_return = int(rng.integers(120, 720))
        else:
            days_since_last_return = max(
                1, int((req_dt - cust["last_return_dt"]).total_seconds() // 86400)
            )

        # Sample request attributes conditioned loosely on customer archetype (with overlap)
        if archetype == "high_risk_abuser":
            category = str(
                rng.choice(
                    PRODUCT_CATEGORIES,
                    p=[0.30, 0.22, 0.14, 0.06, 0.08, 0.20],
                )
            )
            reason = str(
                rng.choice(
                    RETURN_REASONS,
                    p=[0.20, 0.16, 0.08, 0.16, 0.20, 0.10, 0.10],
                )
            )
            condition = str(
                rng.choice(
                    ITEM_CONDITIONS,
                    p=[0.10, 0.28, 0.34, 0.28],
                )
            )
            payment = str(
                rng.choice(
                    PAYMENT_METHODS,
                    p=[0.14, 0.14, 0.12, 0.30, 0.08, 0.22],
                )
            )
            shipping_mismatch = int(rng.random() < 0.42)
            receipt_provided = int(rng.random() < 0.58)
            multi_device = int(rng.random() < 0.48)
            days_since_delivery = int(rng.choice([1, 2, 18, 25, 29, 34, 42]))
        elif archetype == "frequent_returner":
            category = str(
                rng.choice(
                    PRODUCT_CATEGORIES,
                    p=[0.14, 0.36, 0.26, 0.10, 0.08, 0.06],
                )
            )
            reason = str(
                rng.choice(
                    RETURN_REASONS,
                    p=[0.12, 0.08, 0.34, 0.26, 0.05, 0.05, 0.10],
                )
            )
            condition = str(
                rng.choice(
                    ITEM_CONDITIONS,
                    p=[0.22, 0.48, 0.24, 0.06],
                )
            )
            payment = str(
                rng.choice(
                    PAYMENT_METHODS,
                    p=[0.24, 0.24, 0.18, 0.12, 0.10, 0.12],
                )
            )
            shipping_mismatch = int(rng.random() < 0.12)
            receipt_provided = int(rng.random() < 0.86)
            multi_device = int(rng.random() < 0.14)
            days_since_delivery = int(rng.integers(1, 28))
        else:
            category = str(
                rng.choice(
                    PRODUCT_CATEGORIES,
                    p=[0.18, 0.24, 0.16, 0.14, 0.22, 0.06],
                )
            )
            reason = str(
                rng.choice(
                    RETURN_REASONS,
                    p=[0.22, 0.14, 0.24, 0.12, 0.06, 0.14, 0.08],
                )
            )
            condition = str(
                rng.choice(
                    ITEM_CONDITIONS,
                    p=[0.46, 0.38, 0.12, 0.04],
                )
            )
            payment = str(
                rng.choice(
                    PAYMENT_METHODS,
                    p=[0.28, 0.26, 0.20, 0.10, 0.10, 0.06],
                )
            )
            shipping_mismatch = int(rng.random() < 0.05)
            receipt_provided = int(rng.random() < 0.93)
            multi_device = int(rng.random() < 0.04)
            days_since_delivery = int(rng.integers(1, 22))

        low_p, high_p = CATEGORY_BASE_PRICE[category]
        order_amount = round(
            float(
                np.clip(
                    rng.lognormal(
                        mean=np.log((low_p + high_p) * 0.42),
                        sigma=0.45,
                    ),
                    low_p,
                    high_p * 1.15,
                )
            ),
            2,
        )
        is_weekend_return = 1 if req_dt.weekday() >= 5 else 0

        # Compute realistic latent fraud logit with behavioral interactions + noise
        prior_return_rate = prior_returns / max(prior_orders, 1)
        amount_ratio = order_amount / max(prior_avg_val, 35.0)

        logit = -2.85
        logit += 2.40 * max(0.0, prior_return_rate - 0.22)
        logit += 1.45 * shipping_mismatch
        logit += 1.65 * multi_device
        logit += 1.15 * (1 - receipt_provided)
        logit += 1.25 if condition == "Empty Box / Missing Parts" else 0.0
        logit += 0.75 if condition == "Damaged / Worn" and reason == "Changed Mind" else 0.0
        logit += 0.85 if category in ("Electronics", "Luxury & Watches") and order_amount > 450 else 0.0
        logit += 0.70 if amount_ratio > 2.5 else 0.0
        logit += 0.65 if days_since_delivery > 25 else 0.0
        logit += 0.85 if account_age < 45 else 0.0
        logit += 0.70 if days_since_last_return < 7 else 0.0
        logit += 0.45 if payment in ("Cash on Delivery", "Wallet / BNPL") else 0.0
        logit += 0.45 if reason in ("Missing Accessories", "Changed Mind") else 0.0
        logit += 0.20 * is_weekend_return
        logit -= 0.75 if condition == "Unopened / Sealed" and receipt_provided == 1 else 0.0
        logit -= 0.55 if account_age > 365 and prior_return_rate < 0.15 else 0.0
        # Irreducible real-world noise so classes overlap naturally
        logit += float(rng.normal(0.0, 0.45))

        fraud_prob_true = _sigmoid(logit)
        is_fraud = int(rng.random() < fraud_prob_true)

        records.append(
            {
                "order_id": f"ORD-{20260000 + i}",
                "customer_id": cust["customer_id"],
                "customer_email_masked": cust["email_masked"],
                "customer_email_hash": cust["email_hash"],
                "request_timestamp": req_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "product_category": category,
                "return_reason": reason,
                "payment_method": payment,
                "item_condition_claim": condition,
                "order_amount": order_amount,
                "days_since_delivery": days_since_delivery,
                "prior_orders_count": prior_orders,
                "prior_returns_count": prior_returns,
                "account_age_days": account_age,
                "prior_avg_order_value": prior_avg_val,
                "days_since_last_return": days_since_last_return,
                "shipping_address_mismatch": shipping_mismatch,
                "receipt_provided": receipt_provided,
                "is_weekend_return": is_weekend_return,
                "multiple_accounts_same_device": multi_device,
                "is_fraud": is_fraud,
            }
        )

        # Update customer's causal history AFTER recording this event
        new_orders = prior_orders + int(rng.integers(1, 3))
        cust["prior_avg_order_value"] = (
            (prior_avg_val * max(prior_orders, 1) + order_amount)
            / (max(prior_orders, 1) + 1)
        )
        cust["prior_orders_count"] = new_orders
        cust["prior_returns_count"] = prior_returns + 1
        cust["last_return_dt"] = req_dt

    return records


def save_sample_dataset(
    output_path: Path = SAMPLE_CSV_PATH,
    n_records: int = 2400,
    seed: int = RANDOM_SEED,
) -> Path:
    """Write the synthetic dataset to CSV using Python's built-in csv module."""
    import csv

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_return_dataset(n_records=n_records, seed=seed)
    if not rows:
        raise ValueError("Generated dataset is empty.")

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


if __name__ == "__main__":
    path = save_sample_dataset()
    print(f"Saved sample dataset to {path}")
