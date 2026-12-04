"""AI-Powered Return Fraud Risk Detection System - Streamlit Application."""

from __future__ import annotations

import html
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.bootstrap import ensure_initialized
from src.config import (
    ITEM_CONDITIONS,
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX,
    PAYMENT_METHODS,
    PRODUCT_CATEGORIES,
    RETURN_REASONS,
    REVIEW_STATUSES,
)
from src.explainer import batch_score_dataframe, score_and_explain_request
from src.ml_pipeline import compute_financial_cost_metrics, train_and_evaluate
from src.reporting import generate_csv_export, generate_markdown_report
from src.security import validate_return_request, validate_review_update
from src.ui_styles import (
    apply_blue_white_theme,
    render_hero_header,
    render_kpi_tile,
    render_section_banner,
    risk_badge_html,
)

st.set_page_config(
    page_title="Return Fraud Guard | AI Risk Manager",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_blue_white_theme()


@st.cache_resource
def get_app_state():
    return ensure_initialized()


def _init_session_state() -> None:
    defaults = {
        "auth_user": None,
        "failed_attempts": 0,
        "lockout_until": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_login_screen(db) -> None:
    render_hero_header(
        "AI-Powered Return Fraud Risk Detection System",
        "Intelligent risk scoring, explainable fraud analytics, and defensive review workflows for e-commerce operations.",
    )

    col_left, col_mid, col_right = st.columns([1, 1.5, 1])
    with col_mid:
        if db.user_count() == 0:
            render_section_banner("Create the First Administrator")
            st.info("Choose the initial admin username and password. Passwords are stored as salted PBKDF2 hashes.")
            with st.form("initial_admin_form"):
                setup_username = st.text_input("Admin username", max_chars=40)
                setup_name = st.text_input("Display name", value="Risk Administrator", max_chars=80)
                setup_password = st.text_input("Password (12+ characters)", type="password")
                setup_confirm = st.text_input("Confirm password", type="password")
                setup_submit = st.form_submit_button("Create Admin Account", type="primary", width="stretch")
                if setup_submit:
                    if setup_password != setup_confirm:
                        st.error("The passwords do not match.")
                    else:
                        try:
                            db.create_user(setup_username, setup_password, "admin", setup_name)
                            db.log_audit(setup_username, "INITIAL_ADMIN_CREATED", None, "First-run administrator account created")
                            st.success("Admin account created. Sign in with your new credentials.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
            return

        render_section_banner("Secure Analyst & Admin Sign-In")
        now = time.time()
        if st.session_state["lockout_until"] > now:
            remaining = int(st.session_state["lockout_until"] - now)
            st.error(
                f"Too many failed login attempts. Please wait {remaining} seconds before retrying."
            )
            return

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Enter username (e.g., admin or analyst)")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                user = db.authenticate_user(username, password)
                if user:
                    st.session_state["auth_user"] = user
                    st.session_state["failed_attempts"] = 0
                    st.session_state["lockout_until"] = 0.0
                    st.rerun()
                else:
                    st.session_state["failed_attempts"] += 1
                    if st.session_state["failed_attempts"] >= 5:
                        st.session_state["lockout_until"] = time.time() + 30
                        st.error("Account temporarily locked for 30 seconds due to repeated failed logins.")
                    else:
                        left = 5 - st.session_state["failed_attempts"]
                        st.error(f"Invalid credentials. {left} attempts remaining before temporary lockout.")

        with st.expander("Security Controls"):
            st.markdown(
                """
                - Passwords use salted PBKDF2-HMAC-SHA256 hashes and constant-time verification.
                - SQLite queries use bound parameters; customer and order IDs are pseudonymized before storage.
                - Five failed sign-in attempts trigger a short session lockout.
                """
            )


def _style_mpl_ax(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")


def render_overview_page(df: pd.DataFrame, metrics: dict) -> None:
    render_hero_header(
        "Return Fraud Risk Overview & Analytics",
        "Real-time monitoring of suspicious e-commerce return requests, financial exposure, and behavioral trends.",
    )

    total_reqs = len(df)
    high_df = df[df["risk_level"] == "High"]
    med_df = df[df["risk_level"] == "Medium"]
    pending_df = df[df["review_status"] == "Pending Review"]
    exposure_val = float(high_df["order_amount"].sum()) if not high_df.empty else 0.0
    held_out = metrics.get("held_out_metrics", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_tile("Total Return Requests", f"{total_reqs:,}", "Stored in SQLite")
    with c2:
        pct_high = (len(high_df) / max(total_reqs, 1)) * 100
        render_kpi_tile("High-Risk Flagged", f"{len(high_df):,}", f"{pct_high:.1f}% of all returns")
    with c3:
        render_kpi_tile("Exposure at High Risk", f"${exposure_val:,.0f}", f"{len(pending_df):,} awaiting review")
    with c4:
        render_kpi_tile(
            "Held-Out F1 / Precision",
            f"{held_out.get('f1_score', 0.0):.2f} / {held_out.get('precision', 0.0):.2f}",
            f"Model: {metrics.get('selected_model', 'N/A')}",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        render_section_banner("Monthly Return Volume by Risk Tier")
        with st.container(border=True):
            chart_df = df.copy()
            chart_df["month"] = pd.to_datetime(chart_df["request_timestamp"]).dt.to_period("M").astype(str)
            monthly = (
                chart_df.groupby(["month", "risk_level"]).size().unstack(fill_value=0)
            )
            for tier in ["Low", "Medium", "High"]:
                if tier not in monthly.columns:
                    monthly[tier] = 0
            monthly = monthly[["Low", "Medium", "High"]]

            fig, ax = plt.subplots(figsize=(6.2, 3.6), facecolor="#FFFFFF")
            monthly.plot(
                kind="bar",
                stacked=True,
                ax=ax,
                color=["#0EA5E9", "#F59E0B", "#EF4444"],
                width=0.72,
            )
            _style_mpl_ax(ax)
            ax.set_xlabel("Month", fontsize=9, color="#334155")
            ax.set_ylabel("Return Requests", fontsize=9, color="#334155")
            ax.legend(title="Risk Level", frameon=False, fontsize=8)
            plt.xticks(rotation=35, ha="right", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_b:
        render_section_banner("Predicted Fraud Probability Distribution")
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6.2, 3.6), facecolor="#FFFFFF")
            probs = df["fraud_probability"].dropna().astype(float)
            sns.histplot(probs, bins=24, kde=True, color="#0066FF", alpha=0.65, ax=ax)
            ax.axvline(LOW_RISK_MAX, color="#16A34A", linestyle="--", linewidth=1.6, label=f"Low/Med ({LOW_RISK_MAX:.2f})")
            ax.axvline(MEDIUM_RISK_MAX, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Med/High ({MEDIUM_RISK_MAX:.2f})")
            _style_mpl_ax(ax)
            ax.set_xlabel("Predicted Fraud Probability", fontsize=9, color="#334155")
            ax.set_ylabel("Count", fontsize=9, color="#334155")
            ax.legend(frameon=False, fontsize=8)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    col_c, col_d = st.columns(2)
    with col_c:
        render_section_banner("High-Risk Rate by Product Category")
        with st.container(border=True):
            cat_stats = (
                df.assign(is_high=(df["risk_level"] == "High").astype(int))
                .groupby("product_category")["is_high"]
                .mean()
                .sort_values(ascending=True)
                * 100
            )
            fig, ax = plt.subplots(figsize=(6.2, 3.5), facecolor="#FFFFFF")
            cat_stats.plot(kind="barh", ax=ax, color="#0066FF")
            _style_mpl_ax(ax)
            ax.set_xlabel("High-Risk Flag Rate (%)", fontsize=9, color="#334155")
            ax.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_d:
        render_section_banner("High-Risk Rate by Payment Method")
        with st.container(border=True):
            pay_stats = (
                df.assign(is_high=(df["risk_level"] == "High").astype(int))
                .groupby("payment_method")["is_high"]
                .mean()
                .sort_values(ascending=True)
                * 100
            )
            fig, ax = plt.subplots(figsize=(6.2, 3.5), facecolor="#FFFFFF")
            pay_stats.plot(kind="barh", ax=ax, color="#0A2540")
            _style_mpl_ax(ax)
            ax.set_xlabel("High-Risk Flag Rate (%)", fontsize=9, color="#334155")
            ax.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


def render_realtime_analyzer_page(db, model_bundle: dict, auth_user: dict) -> None:
    render_hero_header(
        "Real-Time Return Request Risk Analyzer",
        "Submit a new return request for instant ML risk scoring, explainable attribution, and optional SQLite persistence.",
    )

    render_section_banner("Return Request Input Details")
    with st.form("realtime_risk_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            order_id = st.text_input("Order ID *", value=f"ORD-LIVE-{int(time.time()) % 100000}")
            customer_id = st.text_input("Customer ID *", value="CUST-10042")
            customer_email = st.text_input("Customer Email *", value="alex.buyer@example.com")
            product_category = st.selectbox("Product Category *", PRODUCT_CATEGORIES, index=0)
            payment_method = st.selectbox("Payment Method *", PAYMENT_METHODS, index=3)

        with c2:
            return_reason = st.selectbox("Return Reason *", RETURN_REASONS, index=4)
            item_condition = st.selectbox("Claimed Item Condition *", ITEM_CONDITIONS, index=3)
            order_amount = st.number_input("Order Amount ($) *", min_value=1.0, max_value=250000.0, value=890.0, step=10.0)
            days_since_delivery = st.number_input("Days Since Delivery *", min_value=0, max_value=365, value=28)
            account_age_days = st.number_input("Account Age (Days) *", min_value=0, max_value=7300, value=22)

        with c3:
            prior_orders_count = st.number_input("Prior Orders Count *", min_value=0, max_value=5000, value=4)
            prior_returns_count = st.number_input("Prior Returns Count *", min_value=0, max_value=5000, value=3)
            prior_avg_order_value = st.number_input("Historical Avg Order Value ($)", min_value=0.0, max_value=250000.0, value=140.0, step=5.0)
            days_since_last_return = st.number_input("Days Since Last Return", min_value=0, max_value=3650, value=4)
            save_to_db = st.checkbox("Save scored request to SQLite database", value=True)

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            shipping_mismatch = st.checkbox("Shipping Address Mismatch", value=False)
        with f2:
            receipt_provided = st.checkbox("Receipt Provided", value=False)
        with f3:
            is_weekend_return = st.checkbox("Weekend Return Request", value=False)
        with f4:
            multi_device = st.checkbox("Multiple Accounts on Device", value=False)

        submitted = st.form_submit_button("Analyze Fraud Risk", type="primary", width="stretch")

    if submitted:
        payload = {
            "order_id": order_id,
            "customer_id": customer_id,
            "customer_email": customer_email,
            "product_category": product_category,
            "return_reason": return_reason,
            "payment_method": payment_method,
            "item_condition_claim": item_condition,
            "order_amount": order_amount,
            "days_since_delivery": days_since_delivery,
            "prior_orders_count": prior_orders_count,
            "prior_returns_count": prior_returns_count,
            "account_age_days": account_age_days,
            "prior_avg_order_value": prior_avg_order_value,
            "days_since_last_return": days_since_last_return,
            "shipping_address_mismatch": shipping_mismatch,
            "receipt_provided": receipt_provided,
            "is_weekend_return": is_weekend_return,
            "multiple_accounts_same_device": multi_device,
        }
        validation = validate_return_request(payload)
        if not validation.is_valid:
            for err in validation.errors:
                st.error(err)
            return

        cleaned = validation.cleaned
        # Use previously stored requests as observed return history for repeat customers.
        hist = db.fetch_customer_history(cleaned["customer_id"])
        if hist:
            cleaned["prior_returns_count"] = min(
                len(hist), int(cleaned["prior_orders_count"])
            )
            try:
                last_seen = datetime.strptime(
                    hist[0]["request_timestamp"], "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc)
                cleaned["days_since_last_return"] = min(
                    3650, max(0, (datetime.now(timezone.utc) - last_seen).days)
                )
            except (KeyError, TypeError, ValueError):
                pass
        cleaned["request_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        result = score_and_explain_request(cleaned, model_bundle)

        cleaned["fraud_probability"] = result["fraud_probability"]
        cleaned["risk_level"] = result["risk_level"]
        cleaned["top_risk_factors"] = result["top_risk_factors"]
        cleaned["review_status"] = "Pending Review"

        if save_to_db:
            db.upsert_return_request(cleaned)
            db.log_audit(
                auth_user["username"],
                "REALTIME_RISK_SCORED",
                cleaned["order_id"],
                f"Risk={cleaned['risk_level']} ({cleaned['fraud_probability']:.1%})",
            )
            st.cache_resource.clear()

        render_section_banner("Risk Assessment & Explainable Attribution")
        with st.container(border=True):
            m1, m2, m3 = st.columns(3)
            with m1:
                render_kpi_tile("Fraud Probability", f"{result['fraud_probability']:.1%}", "Model score (0-100%)")
            with m2:
                st.markdown(
                    f"""
                    <div class="rf-kpi-tile">
                        <div class="rf-kpi-label">Predicted Risk Tier</div>
                        <div style="margin-top:0.5rem;">{risk_badge_html(result['risk_level'])}</div>
                        <div class="rf-kpi-delta">Masked Email: {cleaned['customer_email_masked']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m3:
                action_rec = (
                    "Hold for manual review"
                    if result["risk_level"] == "High"
                    else ("Request additional verification" if result["risk_level"] == "Medium" else "Apply standard return policy")
                )
                render_kpi_tile("Recommended Action", action_rec, f"Status: {cleaned['review_status']}")

            # Plot local perturbation feature attributions
            top_contribs = [c for c in result["contributions"] if abs(c["impact"]) >= 0.003][:10]
            if top_contribs:
                contrib_df = pd.DataFrame(top_contribs).iloc[::-1]
                fig, ax = plt.subplots(figsize=(8.0, 3.8), facecolor="#FFFFFF")
                colors = ["#EF4444" if v > 0 else "#16A34A" for v in contrib_df["impact"]]
                ax.barh(contrib_df["label"], contrib_df["impact"] * 100, color=colors)
                ax.axvline(0, color="#64748B", linewidth=1.0)
                _style_mpl_ax(ax)
                ax.set_xlabel("Impact on Fraud Probability (percentage points)", fontsize=9)
                ax.set_title("Why This Return Was Flagged (Model Feature Attribution)", fontsize=10, fontweight="bold", color="#072654")
                plt.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

            st.markdown("**Top Contributing Factors:**")
            for drv in result["top_drivers"]:
                sign = "+" if drv["impact"] > 0 else ""
                st.write(f"- **{drv['label']}** (`{drv['value']}`): {sign}{drv['impact']:.1%} risk contribution ({drv['direction']})")

            if hist:
                st.markdown(f"**Historical Return Records for `{cleaned['customer_id']}`:**")
                st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)


def render_data_management_page(db, df: pd.DataFrame, model_bundle: dict, auth_user: dict) -> None:
    render_hero_header(
        "Transaction & Customer Return Data Management",
        "Search masked transaction logs, inspect customer return patterns, and batch-score uploaded CSV requests.",
    )

    render_section_banner("Filter Return Transactions")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        risk_filter = st.multiselect("Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    with f2:
        cat_filter = st.multiselect("Category", PRODUCT_CATEGORIES, default=PRODUCT_CATEGORIES)
    with f3:
        status_filter = st.selectbox("Review Status", ["All"] + REVIEW_STATUSES)
    with f4:
        search_q = st.text_input("Search Order / Customer ID", placeholder="e.g. ORD- or CUST-")

    filtered = df[
        df["risk_level"].isin(risk_filter) & df["product_category"].isin(cat_filter)
    ].copy()
    if status_filter != "All":
        filtered = filtered[filtered["review_status"] == status_filter]
    if search_q.strip():
        q = search_q.strip().upper()
        filtered = filtered[
            filtered["order_id"].str.upper().str.contains(q, na=False)
            | filtered["customer_id"].str.upper().str.contains(q, na=False)
        ]

    display_cols = [
        "order_id",
        "customer_id",
        "customer_email_masked",
        "request_timestamp",
        "product_category",
        "return_reason",
        "item_condition_claim",
        "order_amount",
        "fraud_probability",
        "risk_level",
        "review_status",
        "top_risk_factors",
    ]
    st.caption(f"Showing {len(filtered):,} matching records (PII masked for privacy).")
    st.dataframe(filtered[display_cols].head(300), width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        render_section_banner("Customer Return Pattern Inspector")
        unique_custs = sorted(df["customer_id"].unique().tolist())
        selected_cust = st.selectbox("Select Customer ID", unique_custs)
        cust_rows = db.fetch_customer_history(selected_cust)
        if cust_rows:
            cust_df = pd.DataFrame(cust_rows)
            avg_prob = float(cust_df["fraud_probability"].fillna(0).mean())
            total_amt = float(cust_df["order_amount"].sum())
            st.write(f"**Records:** {len(cust_df)} | **Total Returned Value:** ${total_amt:,.2f} | **Avg Risk Score:** {avg_prob:.1%}")
            st.dataframe(cust_df, width="stretch", hide_index=True)

    with col_right:
        render_section_banner("Batch CSV Scoring (Validated Import)")
        uploaded = st.file_uploader("Upload Return Requests CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                required_cols = {
                    "order_id",
                    "customer_id",
                    "product_category",
                    "return_reason",
                    "payment_method",
                    "item_condition_claim",
                    "order_amount",
                    "days_since_delivery",
                    "prior_orders_count",
                    "prior_returns_count",
                    "account_age_days",
                    "prior_avg_order_value",
                    "days_since_last_return",
                    "shipping_address_mismatch",
                    "receipt_provided",
                    "is_weekend_return",
                    "multiple_accounts_same_device",
                }
                missing = sorted(required_cols - set(batch_raw.columns))
                if missing:
                    st.error(f"Missing required CSV columns: {', '.join(missing)}")
                else:
                    validated_rows = []
                    validation_errors = []
                    for _, source_row in batch_raw.iterrows():
                        payload = source_row.to_dict()
                        payload.setdefault(
                            "customer_email",
                            f"{str(payload.get('customer_id', 'customer'))}@import.example",
                        )
                        checked = validate_return_request(payload)
                        if checked.is_valid:
                            validated_rows.append(checked.cleaned)
                        elif len(validation_errors) < 5:
                            validation_errors.extend(checked.errors[:2])
                    if validation_errors:
                        st.warning(
                            f"Skipped {len(batch_raw) - len(validated_rows)} invalid rows. "
                            f"Examples: {'; '.join(validation_errors)}"
                        )
                    if not validated_rows:
                        st.error("No valid rows are available to score.")
                        return
                    scored_batch = batch_score_dataframe(pd.DataFrame(validated_rows), model_bundle)
                    st.success(f"Scored {len(scored_batch)} return requests.")
                    st.dataframe(
                        scored_batch[["order_id", "customer_id", "order_amount", "fraud_probability", "risk_level", "top_risk_factors"]].head(50),
                        width="stretch",
                        hide_index=True,
                    )
                    if auth_user["role"] == "admin" and st.button("Persist Scored Batch to SQLite"):
                        for rec in scored_batch.to_dict(orient="records"):
                            rec["request_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                            rec["review_status"] = "Pending Review"
                            db.upsert_return_request(rec)
                        db.log_audit(auth_user["username"], "BATCH_CSV_IMPORTED", None, f"Imported {len(scored_batch)} validated rows")
                        st.cache_resource.clear()
                        st.success("Valid batch rows persisted to SQLite.")
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")


def render_admin_panel(db, auth_user: dict) -> None:
    render_hero_header(
        "Admin Panel: Flagged Transactions & Security Audit",
        "Review Medium/High risk return requests, record fraud dispositions, and inspect immutable audit logs.",
    )

    tab_review, tab_audit = st.tabs(["Flagged Return Queue", "Security & Audit Logs"])

    with tab_review:
        render_section_banner("Flagged Return Queue (High & Medium Risk)")
        status_opt = st.selectbox("Filter Queue by Status", ["Pending Review", "All"] + [s for s in REVIEW_STATUSES if s != "Pending Review"])
        flagged = db.fetch_flagged_returns(("High", "Medium"), status_filter=status_opt)
        if not flagged:
            st.info("No flagged transactions match the selected filter.")
        else:
            flagged_df = pd.DataFrame(flagged)
            st.dataframe(
                flagged_df[
                    [
                        "order_id",
                        "customer_id",
                        "customer_email_masked",
                        "product_category",
                        "order_amount",
                        "fraud_probability",
                        "risk_level",
                        "review_status",
                        "top_risk_factors",
                    ]
                ].head(150),
                width="stretch",
                hide_index=True,
            )

            render_section_banner("Adjudicate Selected Return Request")
            if auth_user["role"] != "admin":
                st.warning("Read-only view: Sign in as `admin` to approve, reject, or escalate flagged orders.")
            else:
                order_choices = flagged_df["order_id"].tolist()[:150]
                chosen_order = st.selectbox("Select Order ID to Review", order_choices)
                chosen_row = flagged_df[flagged_df["order_id"] == chosen_order].iloc[0]

                c1, c2 = st.columns([1.2, 1])
                with c1:
                    st.markdown(
                        f"""
                        - **Customer:** `{chosen_row['customer_id']}` ({chosen_row['customer_email_masked']})
                        - **Category / Reason:** {chosen_row['product_category']} — {chosen_row['return_reason']}
                        - **Item Condition:** {chosen_row['item_condition_claim']}
                        - **Amount:** ${float(chosen_row['order_amount']):,.2f} | **Risk:** {chosen_row['risk_level']} ({float(chosen_row['fraud_probability']):.1%})
                        - **Primary Signals:** {chosen_row['top_risk_factors']}
                        """
                    )
                with c2:
                    with st.form("admin_review_form"):
                        new_status = st.selectbox("Review Decision", REVIEW_STATUSES, index=REVIEW_STATUSES.index(chosen_row["review_status"]) if chosen_row["review_status"] in REVIEW_STATUSES else 0)
                        notes = st.text_area("Reviewer Notes", value=str(chosen_row.get("reviewer_notes") or ""), max_chars=400)
                        update_btn = st.form_submit_button("Save Decision", type="primary", width="stretch")
                        if update_btn:
                            ok, clean_status, clean_notes = validate_review_update(new_status, notes)
                            if not ok:
                                st.error(clean_notes)
                            elif db.update_review_decision(chosen_order, clean_status, auth_user["username"], clean_notes):
                                st.cache_resource.clear()
                                st.success(f"Updated {chosen_order} -> {clean_status}")
                                st.rerun()

    with tab_audit:
        render_section_banner("System Security & Review Audit Trail")
        logs = db.fetch_audit_logs(limit=120)
        if logs:
            st.dataframe(pd.DataFrame(logs), width="stretch", hide_index=True)
        else:
            st.info("No audit log events recorded yet.")


def render_model_evaluation_page(metrics: dict, auth_user: dict) -> None:
    render_hero_header(
        "ML Model Performance, Confusion Matrix & Cost Analysis",
        "Honest held-out temporal test evaluation (80/20 split), overfitting check, and false-positive business cost modeling.",
    )

    held = metrics["held_out_metrics"]
    cm = held["confusion_matrix"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_tile("Precision", f"{held['precision']:.3f}", "Flagged accuracy")
    with c2:
        render_kpi_tile("Recall", f"{held['recall']:.3f}", "Fraud capture rate")
    with c3:
        render_kpi_tile("F1-Score", f"{held['f1_score']:.3f}", f"Train F1: {held['train_f1_score']:.3f}")
    with c4:
        render_kpi_tile("ROC-AUC / PR-AUC", f"{held['roc_auc']:.3f} / {held['pr_auc']:.3f}", "Held-out ranking")
    with c5:
        render_kpi_tile("Overfitting Gap", f"{held['generalization_gap_f1']:+.3f}", "Train F1 minus Test F1")

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        render_section_banner("Held-Out Confusion Matrix")
        with st.container(border=True):
            cm_arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            fig, ax = plt.subplots(figsize=(5.0, 3.8), facecolor="#FFFFFF")
            sns.heatmap(
                cm_arr,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred: Legit", "Pred: Fraud"],
                yticklabels=["Actual: Legit", "Actual: Fraud"],
                ax=ax,
            )
            ax.set_title(f"Test Set (n={metrics['test_rows']})", fontsize=10, fontweight="bold", color="#072654")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_right:
        render_section_banner("5-Fold Cross-Validation Model Comparison (Train Split Only)")
        cv_df = pd.DataFrame(metrics["cv_comparison"])
        st.dataframe(cv_df, width="stretch", hide_index=True)

        render_section_banner("Threshold & False-Positive Cost Sensitivity")
        thr_df = pd.DataFrame(metrics["threshold_analysis"])
        st.dataframe(thr_df, width="stretch", hide_index=True)

    render_section_banner("Interactive False-Positive Cost Impact (Held-Out Test Set)")
    fp_cost_input = st.slider(
        "Estimated Cost per False Positive (Manual review + customer friction, $)",
        min_value=5.0,
        max_value=75.0,
        value=float(metrics["financial_cost_analysis"]["fp_cost_per_case"]),
        step=1.0,
    )
    cost = metrics["financial_cost_analysis"]
    recomputed_fp_cost = cost["fp_count"] * fp_cost_input
    recomputed_net = cost["prevented_fraud_loss"] - recomputed_fp_cost
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_tile("False Positives (FP)", f"{cost['fp_count']}", f"Cost: ${recomputed_fp_cost:,.2f}")
    with k2:
        render_kpi_tile("Missed Frauds (FN)", f"{cost['fn_count']}", f"Loss: ${cost['total_false_negative_loss']:,.2f}")
    with k3:
        render_kpi_tile("Prevented Loss (TP)", f"${cost['prevented_fraud_loss']:,.2f}", f"{cost['tp_count']} frauds blocked")
    with k4:
        render_kpi_tile("Net Savings", f"${recomputed_net:,.2f}", "Prevented - FP Friction")

    render_section_banner("Honest Model Evaluation & Limitations")
    with st.container(border=True):
        for note in metrics.get("honest_notes", []):
            st.write(f"- {note}")

    if auth_user["role"] == "admin":
        if st.button("Retrain ML Pipeline on Sample Dataset"):
            new_metrics = train_and_evaluate()
            st.cache_resource.clear()
            st.success(f"Retrained! Selected model: {new_metrics['selected_model']} (Test F1: {new_metrics['held_out_metrics']['f1_score']:.4f})")
            st.rerun()


def render_reports_page(df: pd.DataFrame, metrics: dict) -> None:
    render_hero_header(
        "Exportable Fraud Detection Reports",
        "Download formula-injection-safe CSV extracts with masked PII or executive Markdown audit reports.",
    )

    records = df.to_dict(orient="records")
    csv_bytes = generate_csv_export(records)
    md_report = generate_markdown_report(records, metrics)

    c1, c2 = st.columns(2)
    with c1:
        render_section_banner("Sanitized Transaction CSV Export")
        with st.container(border=True):
            st.write("Includes masked customer emails, risk probabilities, review status, and primary risk drivers.")
            st.download_button(
                label="Download CSV Report",
                data=csv_bytes,
                file_name="return_fraud_risk_export.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
    with c2:
        render_section_banner("Executive Markdown Audit Report")
        with st.container(border=True):
            st.write("Summarizes portfolio exposure, held-out ML metrics, confusion matrix, and top flagged orders.")
            st.download_button(
                label="Download Markdown Report",
                data=md_report.encode("utf-8"),
                file_name="fraud_risk_executive_report.md",
                mime="text/markdown",
                type="primary",
                width="stretch",
            )

    render_section_banner("Report Preview")
    with st.container(border=True):
        st.markdown(md_report)


def main() -> None:
    _init_session_state()
    db, model_bundle, metrics = get_app_state()

    if st.session_state["auth_user"] is None:
        render_login_screen(db)
        return

    auth_user = st.session_state["auth_user"]
    records = db.fetch_all_returns()
    df = pd.DataFrame(records)

    total_count = len(df)
    high_count = int((df["risk_level"] == "High").sum()) if total_count else 0
    pending_count = int((df["review_status"] == "Pending Review").sum()) if total_count else 0

    nav_pages = [
        "Risk Overview & Analytics",
        "Real-Time Risk Analyzer",
        "Transactions & Customer Data",
        "Admin Review Panel",
        "Model Performance & Cost",
        "Exportable Reports",
    ]

    initials = html.escape((auth_user["full_name"][:1] or auth_user["username"][:1] or "U").upper())
    safe_name = html.escape(auth_user["full_name"])
    safe_role = html.escape(auth_user["role"].upper())
    safe_model = html.escape(str(metrics.get("selected_model", "Random Forest")))

    shield_svg = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<polyline points="9 12 11 14 15 10"/></svg>'
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rf-sb-brand">
                <div class="rf-sb-brand-row">
                    <div class="rf-sb-logo">{shield_svg}</div>
                    <div>
                        <div class="rf-sb-title">Return Fraud Guard</div>
                        <div class="rf-sb-sub">AI Risk Manager Suite</div>
                    </div>
                </div>
                <div class="rf-sb-pill"><span class="rf-live-dot"></span>Real-Time Defense</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="rf-sb-user">
                <div class="rf-sb-avatar">{initials}</div>
                <div>
                    <div class="rf-sb-username">{safe_name}</div>
                    <div class="rf-sb-role">{safe_role}</div>
                </div>
            </div>
            <div class="rf-sb-nav-label">Workspace Navigation</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            nav_pages,
            label_visibility="collapsed",
        )
        st.markdown(
            f"""
            <div class="rf-sb-pulse">
                <div class="rf-sb-pulse-title">Live Risk Pulse</div>
                <div class="rf-sb-pulse-row"><span>Total Returns</span><span class="rf-sb-pulse-val">{total_count:,}</span></div>
                <div class="rf-sb-pulse-row"><span>High-Risk Flagged</span><span class="rf-sb-pulse-val">{high_count:,}</span></div>
                <div class="rf-sb-pulse-row"><span>Pending Review</span><span class="rf-sb-pulse-val">{pending_count:,}</span></div>
                <div class="rf-sb-pulse-row"><span>Active Model</span><span class="rf-sb-pulse-val">{safe_model}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", width="stretch"):
            db.log_audit(auth_user["username"], "LOGOUT", None, "User signed out")
            st.session_state["auth_user"] = None
            st.rerun()

    if page == "Risk Overview & Analytics":
        render_overview_page(df, metrics)
    elif page == "Real-Time Risk Analyzer":
        render_realtime_analyzer_page(db, model_bundle, auth_user)
    elif page == "Transactions & Customer Data":
        render_data_management_page(db, df, model_bundle, auth_user)
    elif page == "Admin Review Panel":
        render_admin_panel(db, auth_user)
    elif page == "Model Performance & Cost":
        render_model_evaluation_page(metrics, auth_user)
    elif page == "Exportable Reports":
        render_reports_page(df, metrics)


if __name__ == "__main__":
    main()
