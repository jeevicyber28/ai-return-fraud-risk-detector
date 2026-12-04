"""Application bootstrapper: ensures sample dataset, trained ML bundle, and SQLite DB exist."""

from __future__ import annotations

import pandas as pd

from src.config import METRICS_PATH, MODEL_PATH, SAMPLE_CSV_PATH
from src.data_generator import save_sample_dataset
from src.database import FraudDatabase
from src.explainer import batch_score_dataframe
from src.ml_pipeline import load_metrics, load_model_bundle, train_and_evaluate


def ensure_initialized() -> tuple[FraudDatabase, dict, dict]:
    """Initialize sample dataset, trained model bundle, metrics JSON, and SQLite database."""
    if not SAMPLE_CSV_PATH.exists():
        save_sample_dataset(SAMPLE_CSV_PATH)

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        metrics = train_and_evaluate()
    else:
        metrics = load_metrics()

    model_bundle = load_model_bundle()
    db = FraudDatabase()

    if not db.fetch_all_returns():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
        scored_df = batch_score_dataframe(raw_df, model_bundle)
        scored_df["review_status"] = scored_df["risk_level"].apply(
            lambda lvl: "Pending Review" if lvl in ("High", "Medium") else "Approved"
        )
        records = scored_df.to_dict(orient="records")
        inserted = db.bulk_insert_if_empty(records)
        if inserted > 0:
            db.log_audit(
                "system",
                "INITIAL_DATASET_SEEDED",
                None,
                f"Seeded {inserted} scored return requests into SQLite",
            )

    return db, model_bundle, metrics
