"""Application settings and controlled vocabularies."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = DATA_DIR / "return_fraud.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_returns.csv"
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

RANDOM_SEED = 42
TEST_SIZE = 0.25
LOW_RISK_MAX = 0.35
MEDIUM_RISK_MAX = 0.70
DEFAULT_FALSE_POSITIVE_COST = 18.0
DEFAULT_FALSE_NEGATIVE_RECOVERY_RATE = 0.85

PRODUCT_CATEGORIES = ["Electronics", "Fashion", "Footwear", "Beauty", "Home & Kitchen", "Luxury & Watches"]
RETURN_REASONS = [
    "Defective / Not Working", "Wrong Item Received", "Size / Fit Issue", "Changed Mind",
    "Missing Accessories", "Damaged in Transit", "Not as Described",
]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking", "Wallet / BNPL"]
ITEM_CONDITIONS = ["Unopened / Sealed", "Opened - Like New", "Damaged / Worn", "Empty Box / Missing Parts"]
REVIEW_STATUSES = ["Pending Review", "Approved", "Rejected (Fraud Confirmed)", "Escalated to Risk Team"]

NUMERIC_FEATURES = [
    "order_amount", "days_since_delivery", "prior_orders_count", "prior_returns_count",
    "account_age_days", "prior_avg_order_value", "days_since_last_return",
    "shipping_address_mismatch", "receipt_provided", "is_weekend_return",
    "multiple_accounts_same_device",
]
CATEGORICAL_FEATURES = ["product_category", "return_reason", "payment_method", "item_condition_claim"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "is_fraud"

