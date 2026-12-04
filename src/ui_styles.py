"""Refined Blue-and-White Fintech UI styling with custom SVG icons and clean toolbar."""

from __future__ import annotations

import html
import streamlit as st


def apply_blue_white_theme() -> None:
    """Inject modern blue-and-white fintech CSS, custom SVG nav icons, and clean header."""
    st.markdown(
        """
        <style>
        /* Hide Streamlit Deploy button & developer chrome while keeping sidebar toggle */
        div[data-testid="stAppDeployButton"],
        div[data-testid="stToolbarActions"],
        #MainMenu,
        footer {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* Soft ice-azure canvas so pure white cards pop cleanly */
        .stApp {
            background: linear-gradient(160deg, #EBF4FF 0%, #D9ECFF 52%, #C7E2FF 100%);
            color: #0A2540;
        }

        /* Crisp centered workspace */
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        /* ---------------- SIDEBAR REDESIGN ---------------- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F7FBFF 100%);
            border-right: 1px solid #CFE3FF;
            box-shadow: 6px 0 24px rgba(10, 37, 64, 0.06);
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.9rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        /* Sidebar Brand Card */
        .rf-sb-brand {
            background: linear-gradient(135deg, #0A2540 0%, #0052CC 58%, #0077FF 100%);
            border-radius: 14px;
            padding: 1.05rem 1.1rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 10px 24px rgba(0, 102, 255, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.16);
        }
        .rf-sb-brand-row {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .rf-sb-logo {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.28);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .rf-sb-title {
            color: #FFFFFF !important;
            font-weight: 800;
            font-size: 1.03rem;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .rf-sb-sub {
            color: #BAE6FD !important;
            font-size: 0.74rem;
            font-weight: 600;
            margin-top: 0.14rem;
        }
        .rf-sb-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            margin-top: 0.68rem;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            background: rgba(14, 165, 233, 0.22);
            border: 1px solid rgba(125, 211, 252, 0.45);
            color: #E0F2FE !important;
            font-size: 0.67rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        /* Pure CSS live indicator dot */
        .rf-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #38BDF8;
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.28);
            display: inline-block;
            flex-shrink: 0;
        }
        .rf-live-dot-blue {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #0066FF;
            box-shadow: 0 0 0 3px rgba(0, 102, 255, 0.18);
            display: inline-block;
            flex-shrink: 0;
        }

        /* Sidebar User Profile Card */
        .rf-sb-user {
            background: #F4F9FF;
            border: 1px solid #D6E8FF;
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.95rem;
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .rf-sb-avatar {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(135deg, #0066FF 0%, #0EA5E9 100%);
            color: #FFFFFF !important;
            font-weight: 800;
            font-size: 0.86rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .rf-sb-username {
            color: #0A2540 !important;
            font-weight: 700;
            font-size: 0.86rem;
            line-height: 1.2;
        }
        .rf-sb-role {
            display: inline-block;
            margin-top: 0.18rem;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            background: #E0EEFF;
            color: #0052CC !important;
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* Sidebar Section Label */
        .rf-sb-nav-label {
            color: #64748B !important;
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0.25rem 0 0.35rem 0.2rem;
        }

        /* Transform st.radio inside sidebar into sleek SaaS nav pills with custom SVG icons */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.32rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.54rem 0.78rem !important;
            margin: 0 !important;
            width: 100%;
            cursor: pointer;
            display: flex !important;
            align-items: center !important;
            gap: 0.62rem !important;
            transition: all 0.16s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {
            content: "";
            width: 16px;
            height: 16px;
            flex-shrink: 0;
            background-color: #3B82F6;
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
        }
        /* 1: Bar Chart / Analytics */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><line x1='18' y1='20' x2='18' y2='10'/><line x1='12' y1='20' x2='12' y2='4'/><line x1='6' y1='20' x2='6' y2='14'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><line x1='18' y1='20' x2='18' y2='10'/><line x1='12' y1='20' x2='12' y2='4'/><line x1='6' y1='20' x2='6' y2='14'/></svg>");
        }
        /* 2: Radar / Activity Pulse */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(2)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>");
        }
        /* 3: Database / Transactions */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(3)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><ellipse cx='12' cy='5' rx='9' ry='3'/><path d='M21 12c0 1.66-4 3-9 3s-9-1.34-9-3'/><path d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><ellipse cx='12' cy='5' rx='9' ry='3'/><path d='M21 12c0 1.66-4 3-9 3s-9-1.34-9-3'/><path d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/></svg>");
        }
        /* 4: Shield Check / Admin Review */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(4)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/><polyline points='9 12 11 14 15 10'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/><polyline points='9 12 11 14 15 10'/></svg>");
        }
        /* 5: Sliders / Model Performance */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(5)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='3'/><path d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1.02 1.4 1.12H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='3'/><path d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1.02 1.4 1.12H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/></svg>");
        }
        /* 6: File Text / Export Reports */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(6)::before {
            -webkit-mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><polyline points='14 2 14 8 20 8'/><line x1='16' y1='13' x2='8' y2='13'/><line x1='16' y1='17' x2='8' y2='17'/></svg>");
            mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><polyline points='14 2 14 8 20 8'/><line x1='16' y1='13' x2='8' y2='13'/><line x1='16' y1='17' x2='8' y2='17'/></svg>");
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            color: #1E293B !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: #EFF6FF;
            border-color: #BFDBFE;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, #0066FF 0%, #0284C7 100%) !important;
            border-color: #0066FF !important;
            box-shadow: 0 5px 14px rgba(0, 102, 255, 0.25);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before {
            background-color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        /* Sidebar Live Pulse Summary Box */
        .rf-sb-pulse {
            background: #F4F9FF;
            border: 1px solid #D6E8FF;
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.8rem;
            margin-bottom: 0.75rem;
        }
        .rf-sb-pulse-title {
            color: #0A2540 !important;
            font-size: 0.73rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }
        .rf-sb-pulse-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.79rem;
            color: #475569 !important;
            padding: 0.16rem 0;
        }
        .rf-sb-pulse-val {
            color: #0052CC !important;
            font-weight: 700;
        }

        /* ---------------- MAIN CARDS & HEADERS ---------------- */
        .rf-hero-card {
            background: #FFFFFF;
            border-radius: 16px;
            border-top: 6px solid #0066FF;
            box-shadow: 0 10px 28px rgba(10, 37, 64, 0.08);
            padding: 1.35rem 1.7rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .rf-hero-title {
            color: #0A2540;
            font-size: 1.62rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .rf-hero-sub {
            color: #52667A;
            font-size: 0.94rem;
            margin: 0;
        }
        .rf-hero-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.48rem;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #0052CC;
            padding: 0.4rem 0.9rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            white-space: nowrap;
        }

        /* Sleek Navy-to-Royal-Blue section banners */
        .rf-section-banner {
            background: linear-gradient(90deg, #0A2540 0%, #0052CC 55%, #0077FF 100%);
            color: #FFFFFF !important;
            padding: 0.68rem 1.15rem;
            border-radius: 12px 12px 0 0;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.01em;
            margin-top: 0.7rem;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.12);
        }

        /* KPI metric tiles */
        .rf-kpi-tile {
            background: #FFFFFF;
            border-radius: 14px;
            border-top: 4px solid #0066FF;
            border-left: 1px solid #E2EFFF;
            border-right: 1px solid #E2EFFF;
            border-bottom: 1px solid #E2EFFF;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 6px 18px rgba(10, 37, 64, 0.06);
            margin-bottom: 0.75rem;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .rf-kpi-tile:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(0, 102, 255, 0.12);
        }
        .rf-kpi-label {
            color: #52667A;
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .rf-kpi-value {
            color: #0A2540;
            font-size: 1.52rem;
            font-weight: 800;
            margin-top: 0.22rem;
        }
        .rf-kpi-delta {
            display: inline-block;
            margin-top: 0.3rem;
            padding: 0.12rem 0.55rem;
            border-radius: 999px;
            background: #EFF6FF;
            color: #0052CC;
            font-size: 0.76rem;
            font-weight: 600;
        }

        /* Semantic risk badges */
        .rf-badge {
            display: inline-block;
            padding: 0.24rem 0.78rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .rf-badge-low { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .rf-badge-medium { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
        .rf-badge-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }

        /* Elevated white containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-radius: 0 0 14px 14px;
            padding: 0.95rem 1.1rem;
            border: 1px solid #D6E8FF;
            box-shadow: 0 8px 22px rgba(10, 37, 64, 0.06);
            margin-bottom: 1rem;
        }
        div[data-testid="stForm"] {
            background: #FFFFFF;
            border-radius: 0 0 14px 14px;
            padding: 1.25rem;
            border: 1px solid #D6E8FF;
            box-shadow: 0 8px 22px rgba(10, 37, 64, 0.06);
        }
        div[data-testid="stDataFrame"] {
            background: #FFFFFF;
            border-radius: 12px;
            padding: 0.45rem;
            border: 1px solid #D6E8FF;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.05);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0066FF 0%, #0284C7 100%);
            border: none;
            color: #FFFFFF !important;
            font-weight: 700;
            border-radius: 9px;
            box-shadow: 0 4px 12px rgba(0, 102, 255, 0.24);
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #0052CC 0%, #0369A1 100%);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(title: str, subtitle: str, badge_text: str = "Active Defense Engine") -> None:
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    safe_badge = html.escape(badge_text)
    st.markdown(
        f"""
        <div class="rf-hero-card">
            <div>
                <div class="rf-hero-title">{safe_title}</div>
                <div class="rf-hero-sub">{safe_sub}</div>
            </div>
            <div class="rf-hero-chip"><span class="rf-live-dot-blue"></span>{safe_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_banner(title: str) -> None:
    st.markdown(
        f'<div class="rf-section-banner">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_tile(label: str, value: str, delta: str = "") -> None:
    delta_html = f'<div class="rf-kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="rf-kpi-tile">
            <div class="rf-kpi-label">{html.escape(label)}</div>
            <div class="rf-kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    cls = {
        "Low": "rf-badge-low",
        "Medium": "rf-badge-medium",
        "High": "rf-badge-high",
    }.get(risk_level, "rf-badge-medium")
    return f'<span class="rf-badge {cls}">{html.escape(risk_level)} Risk</span>'
