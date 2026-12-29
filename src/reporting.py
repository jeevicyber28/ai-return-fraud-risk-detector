"""Exportable CSV and audit summary report generation with formula-injection protection."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.security import sanitize_csv_cell


def _escape_md_cell(value: Any) -> str:
    text = str("" if value is None else value)
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def generate_csv_export(records: list[dict[str, Any]]) -> bytes:
    """Export return fraud records to CSV with masked PII and spreadsheet injection neutralization."""
    export_cols = [
        "order_id",
        "customer_id",
        "customer_email_masked",
        "request_timestamp",
        "product_category",
        "return_reason",
        "payment_method",
        "item_condition_claim",
        "order_amount",
        "fraud_probability",
        "risk_level",
        "review_status",
        "top_risk_factors",
        "reviewed_by",
        "reviewed_at",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=export_cols)
    writer.writeheader()
    for row in records:
        safe_row = {col: sanitize_csv_cell(row.get(col, "")) for col in export_cols}
        writer.writerow(safe_row)
    return buf.getvalue().encode("utf-8")


def generate_markdown_report(
    records: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> str:
    """Create an executive fraud risk and ML evaluation report in Markdown format."""
    df = pd.DataFrame(records)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total = len(df)
    high_cnt = int((df["risk_level"] == "High").sum()) if total else 0
    med_cnt = int((df["risk_level"] == "Medium").sum()) if total else 0
    low_cnt = int((df["risk_level"] == "Low").sum()) if total else 0
    high_val = float(df.loc[df["risk_level"] == "High", "order_amount"].sum()) if total else 0.0

    held_out = metrics.get("held_out_metrics", {})
    cm = held_out.get("confusion_matrix", {})
    cost = metrics.get("financial_cost_analysis", {})

    lines = [
        "# AI-Powered Return Fraud Risk Detection Report",
        f"**Generated:** {now_str}",
        "",
        "## 1. Portfolio Risk Summary",
        f"- **Total Return Requests Evaluated:** {total:,}",
        f"- **High Risk Flagged:** {high_cnt:,} (${high_val:,.2f} order value at risk)",
        f"- **Medium Risk Flagged:** {med_cnt:,}",
        f"- **Low Risk Cleared:** {low_cnt:,}",
        "",
        "## 2. Held-Out Model Evaluation (No Data Leakage)",
        f"- **Selected Classifier:** {metrics.get('selected_model', 'N/A')}",
        f"- **Precision:** {held_out.get('precision', 0.0):.4f}",
        f"- **Recall:** {held_out.get('recall', 0.0):.4f}",
        f"- **F1-Score:** {held_out.get('f1_score', 0.0):.4f}",
        f"- **ROC-AUC:** {held_out.get('roc_auc', 0.0):.4f}",
        f"- **PR-AUC:** {held_out.get('pr_auc', 0.0):.4f}",
        f"- **Confusion Matrix:** TN={cm.get('tn', 0)}, FP={cm.get('fp', 0)}, FN={cm.get('fn', 0)}, TP={cm.get('tp', 0)}",
        "",
        "## 3. False-Positive & Financial Cost Analysis (Test Split)",
        f"- **Prevented Fraud Loss (TP):** ${cost.get('prevented_fraud_loss', 0.0):,.2f}",
        f"- **False-Positive Friction Cost (FP):** ${cost.get('total_false_positive_cost', 0.0):,.2f}",
        f"- **Missed Fraud Loss (FN):** ${cost.get('total_false_negative_loss', 0.0):,.2f}",
        f"- **Net Estimated Savings:** ${cost.get('net_savings', 0.0):,.2f}",
        "",
        "## 4. Top High-Risk Flagged Requests",
        "| Order ID | Customer ID | Category | Amount | Fraud Prob | Risk | Status | Primary Signals |",
        "|---|---|---|---:|---:|---|---|---|",
    ]

    if total:
        top_flagged = (
            df[df["risk_level"].isin(["High", "Medium"])]
            .sort_values("fraud_probability", ascending=False)
            .head(15)
        )
        for _, r in top_flagged.iterrows():
            lines.append(
                f"| {_escape_md_cell(r['order_id'])} | {_escape_md_cell(r['customer_id'])} | {_escape_md_cell(r['product_category'])} | "
                f"${float(r['order_amount']):,.2f} | {float(r['fraud_probability']):.1%} | "
                f"{_escape_md_cell(r['risk_level'])} | {_escape_md_cell(r['review_status'])} | {_escape_md_cell(r.get('top_risk_factors', ''))} |"
            )

    return "\n".join(lines)
