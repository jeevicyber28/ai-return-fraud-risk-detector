"""Machine learning training, cross-validation, held-out evaluation, and cost analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DEFAULT_FALSE_NEGATIVE_RECOVERY_RATE,
    DEFAULT_FALSE_POSITIVE_COST,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SAMPLE_CSV_PATH,
)
from src.data_generator import save_sample_dataset
from src.features import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=0.5,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=7,
            min_samples_leaf=12,
            min_samples_split=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=140,
            min_samples_leaf=30,
            l2_regularization=3.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
    }


def compute_financial_cost_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    order_amounts: np.ndarray,
    fp_cost_per_case: float = DEFAULT_FALSE_POSITIVE_COST,
    fn_loss_rate: float = DEFAULT_FALSE_NEGATIVE_RECOVERY_RATE,
) -> dict[str, float]:
    """Quantify merchant financial impact: prevented loss vs false-positive friction cost."""
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    tp_mask = (y_true == 1) & (y_pred == 1)

    fp_count = int(fp_mask.sum())
    fn_count = int(fn_mask.sum())
    tp_count = int(tp_mask.sum())

    total_fp_cost = round(fp_count * float(fp_cost_per_case), 2)
    total_fn_loss = round(float((order_amounts[fn_mask] * fn_loss_rate).sum()), 2)
    prevented_loss = round(float((order_amounts[tp_mask] * fn_loss_rate).sum()), 2)
    net_savings = round(prevented_loss - total_fp_cost, 2)

    return {
        "fp_count": fp_count,
        "fn_count": fn_count,
        "tp_count": tp_count,
        "fp_cost_per_case": float(fp_cost_per_case),
        "total_false_positive_cost": total_fp_cost,
        "total_false_negative_loss": total_fn_loss,
        "prevented_fraud_loss": prevented_loss,
        "net_savings": net_savings,
    }


def _compute_baseline_reference(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute training-only baseline median/mode values for local perturbation explanations."""
    baseline: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        baseline[col] = float(X_train[col].median())
    for col in CATEGORICAL_FEATURES:
        mode_vals = X_train[col].mode()
        baseline[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""
    return baseline


def train_and_evaluate(
    dataset_path: Path = SAMPLE_CSV_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    test_fraction: float = 0.20,
) -> dict[str, Any]:
    """Train candidate pipelines with temporal holdout split, evaluate honestly, and persist bundle."""
    if not dataset_path.exists():
        save_sample_dataset(dataset_path)

    raw_df = pd.read_csv(dataset_path)
    if "request_timestamp" in raw_df.columns:
        raw_df = raw_df.sort_values("request_timestamp").reset_index(drop=True)

    # Strict temporal train/test split to prevent future leakage
    split_idx = int(len(raw_df) * (1.0 - test_fraction))
    train_df = raw_df.iloc[:split_idx].copy()
    test_df = raw_df.iloc[split_idx:].copy()

    X_train = engineer_features(train_df)
    y_train = train_df["is_fraud"].astype(int).to_numpy()
    X_test = engineer_features(test_df)
    y_test = test_df["is_fraud"].astype(int).to_numpy()
    test_amounts = test_df["order_amount"].astype(float).to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in get_candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["precision", "recall", "f1", "roc_auc", "average_precision"],
            n_jobs=1,
        )
        cv_results.append(
            {
                "model_name": name,
                "cv_precision": round(float(scores["test_precision"].mean()), 4),
                "cv_recall": round(float(scores["test_recall"].mean()), 4),
                "cv_f1": round(float(scores["test_f1"].mean()), 4),
                "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
                "cv_pr_auc": round(float(scores["test_average_precision"].mean()), 4),
            }
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

    # Select best model strictly based on CV PR-AUC + F1 (never using test_df for selection)
    best_cv = max(cv_results, key=lambda r: (r["cv_f1"], r["cv_pr_auc"]))
    best_model_name = best_cv["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Single honest evaluation on held-out test set
    train_pred = best_pipeline.predict(X_train)
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
    train_f1 = round(float(f1_score(y_train, train_pred, zero_division=0)), 4)
    test_f1 = round(float(f1_score(y_test, test_pred, zero_division=0)), 4)

    cost_metrics = compute_financial_cost_metrics(y_test, test_pred, test_amounts)

    # Threshold sensitivity table for transparent decision-making
    threshold_analysis = []
    for thr in (0.35, 0.45, 0.50, 0.60, 0.70):
        pred_t = (test_prob >= thr).astype(int)
        costs_t = compute_financial_cost_metrics(y_test, pred_t, test_amounts)
        threshold_analysis.append(
            {
                "threshold": thr,
                "precision": round(float(precision_score(y_test, pred_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred_t, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, pred_t, zero_division=0)), 4),
                "fp_count": costs_t["fp_count"],
                "fn_count": costs_t["fn_count"],
                "total_fp_cost": costs_t["total_false_positive_cost"],
                "total_fn_loss": costs_t["total_false_negative_loss"],
                "net_savings": costs_t["net_savings"],
            }
        )

    metrics_payload: dict[str, Any] = {
        "selected_model": best_model_name,
        "dataset_total_rows": int(len(raw_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fraud_rate": round(float(y_train.mean()), 4),
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "cv_comparison": cv_results,
        "held_out_metrics": {
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
            "f1_score": test_f1,
            "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_prob)), 4),
            "train_f1_score": train_f1,
            "generalization_gap_f1": round(train_f1 - test_f1, 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        },
        "financial_cost_analysis": cost_metrics,
        "threshold_analysis": threshold_analysis,
        "honest_notes": [
            "Model trained and evaluated on a synthetic e-commerce return dataset with temporal holdout (80/20).",
            "Customer historical features are strictly causal (computed prior to each request) to prevent data leakage.",
            "False positives incur customer friction and manual review overhead; threshold tuning balances precision vs recall.",
        ],
    }

    model_bundle = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "feature_columns": ALL_MODEL_FEATURES,
        "baseline_reference": _compute_baseline_reference(X_train),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.exists():
        train_and_evaluate(model_path=model_path)
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    if not metrics_path.exists():
        return train_and_evaluate(metrics_path=metrics_path)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
