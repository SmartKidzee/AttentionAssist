"""Clean, production-grade light UI components for the Driver Drowsiness Monitor."""

from html import escape
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from drowsiness_detector.config import DetectorConfig


def inject_custom_css() -> None:
    """Apply clean, high-contrast light SaaS styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        #MainMenu, footer {visibility: hidden;}

        /* Clean white sidebar with crisp divider */
        section[data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }

        /* Crisp page header */
        .ui-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .ui-header h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0f172a;
        }
        .ui-header p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #64748b;
        }

        /* Elevated white cards */
        .ui-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .ui-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.35rem;
        }
        .ui-value-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }
        .ui-value {
            font-variant-numeric: tabular-nums;
            font-size: 1.5rem;
            font-weight: 700;
            color: #0f172a;
        }

        /* Status pills */
        .ui-pill {
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
        }
        .pill-ok { color: #15803d; background: #dcfce7; }
        .pill-warn { color: #b45309; background: #fef3c7; }
        .pill-danger { color: #b91c1c; background: #fee2e2; }
        .pill-muted { color: #475569; background: #f1f5f9; }

        /* Clean threshold progress track */
        .ui-track {
            position: relative;
            height: 7px;
            border-radius: 999px;
            background: #e2e8f0;
            margin-top: 0.65rem;
        }
        .ui-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.2s ease;
        }
        .ui-marker {
            position: absolute;
            top: -3px;
            width: 2px;
            height: 13px;
            background: #0f172a;
            border-radius: 1px;
        }
        .ui-scale {
            display: flex;
            justify-content: space-between;
            font-size: 0.71rem;
            color: #64748b;
            margin-top: 0.32rem;
            font-variant-numeric: tabular-nums;
        }

        /* State banner */
        .ui-status {
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.85rem;
            border: 1px solid #e2e8f0;
            border-left-width: 4px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .status-ok { background: #f0fdf4; border-color: #bbf7d0; border-left-color: #16a34a; }
        .status-warn { background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; }
        .status-danger { background: #fef2f2; border-color: #fecaca; border-left-color: #dc2626; }
        .status-idle { background: #ffffff; border-color: #e2e8f0; border-left-color: #94a3b8; }

        /* Clean borders on Streamlit bordered containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border-color: #e2e8f0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean page header."""
    st.markdown(
        f"""
        <div class="ui-header">
            <div>
                <h1>{escape(title)}</h1>
                <p>{escape(subtitle)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(status: str, face_detected: bool, subtitle: str = "") -> None:
    """Render a high-contrast status banner."""
    upper = status.upper()
    if not face_detected and upper in ("NO FACE", "WAITING"):
        cls = "status-idle"
        title_color = "#334155"
        label = "Ready to Monitor" if upper == "WAITING" else "No Face Detected"
        desc = subtitle or "Start the camera or upload media to begin."
    elif "DROWSY" in upper:
        cls = "status-danger"
        title_color = "#b91c1c"
        label = "Drowsiness Alert" if upper == "DROWSY" else "Drowsiness & Yawning Alert"
        desc = subtitle or "Eyes closed below EAR threshold."
    elif "YAWNING" in upper:
        cls = "status-warn"
        title_color = "#b45309"
        label = "Yawning Detected"
        desc = subtitle or "Mouth opening exceeded MAR threshold."
    else:
        cls = "status-ok"
        title_color = "#15803d"
        label = "Driver Attentive"
        desc = subtitle or "Eye and mouth metrics are within safe bounds."

    st.markdown(
        f"""
        <div class="ui-status {cls}">
            <div style="font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:#64748b;">Status</div>
            <div style="font-size:1.15rem; font-weight:700; color:{title_color}; margin-top:2px;">{escape(label)}</div>
            <div style="font-size:0.84rem; color:#475569; margin-top:2px;">{escape(desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_gauge(
    label: str,
    value: float,
    threshold: float,
    max_scale: float,
    low_is_alert: bool,
    face_detected: bool,
) -> None:
    """Render a clean white gauge card with threshold notch."""
    pct = max(0.0, min(100.0, (value / max_scale) * 100.0))
    thresh_pct = max(0.0, min(100.0, (threshold / max_scale) * 100.0))

    if not face_detected:
        pill_cls, pill_text, fill_color = "pill-muted", "Idle", "#94a3b8"
    elif low_is_alert:
        is_bad = value < threshold
        pill_cls = "pill-danger" if is_bad else "pill-ok"
        pill_text = "Closed" if is_bad else "Open"
        fill_color = "#dc2626" if is_bad else "#16a34a"
    else:
        is_bad = value > threshold
        pill_cls = "pill-warn" if is_bad else "pill-ok"
        pill_text = "Yawning" if is_bad else "Normal"
        fill_color = "#d97706" if is_bad else "#2563eb"

    comparator = "Min" if low_is_alert else "Max"
    st.markdown(
        f"""
        <div class="ui-card">
            <div class="ui-label">{escape(label)}</div>
            <div class="ui-value-row">
                <span class="ui-value">{value:.3f}</span>
                <span class="ui-pill {pill_cls}">{pill_text}</span>
            </div>
            <div class="ui-track">
                <div class="ui-fill" style="width:{pct:.1f}%; background:{fill_color};"></div>
                <div class="ui-marker" style="left:{thresh_pct:.1f}%;"></div>
            </div>
            <div class="ui-scale">
                <span>0.00</span>
                <span>{comparator}: {threshold:.2f}</span>
                <span>{max_scale:.2f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_counter_pair(
    left_label: str,
    left_value: str,
    right_label: str,
    right_value: str,
) -> None:
    """Render a crisp two-column stat card."""
    st.markdown(
        f"""
        <div class="ui-card">
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem;">
                <div>
                    <div class="ui-label">{escape(left_label)}</div>
                    <div class="ui-value" style="font-size:1.3rem;">{escape(left_value)}</div>
                </div>
                <div style="border-left:1px solid #e2e8f0; padding-left:0.75rem;">
                    <div class="ui-label">{escape(right_label)}</div>
                    <div class="ui-value" style="font-size:1.3rem;">{escape(right_value)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_fatigue_chart(history: List[Dict[str, float]], config: DetectorConfig) -> alt.LayerChart:
    """Build a crisp light-theme Altair line chart for EAR and MAR."""
    df = pd.DataFrame(history)
    melted = df.melt(id_vars=["step"], value_vars=["EAR", "MAR"], var_name="Metric", value_name="Value")

    lines = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("step:Q", title="Sample", axis=alt.Axis(grid=False, labelColor="#64748b", titleColor="#64748b")),
            y=alt.Y(
                "Value:Q",
                scale=alt.Scale(domain=[0, 1.0]),
                axis=alt.Axis(gridColor="#e2e8f0", labelColor="#64748b", titleColor="#64748b"),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["EAR", "MAR"], range=["#16a34a", "#2563eb"]),
                legend=alt.Legend(orient="top", title=None, labelColor="#334155"),
            ),
        )
    )

    rules_df = pd.DataFrame(
        [
            {"y": config.ear_threshold, "Threshold": f"EAR Min ({config.ear_threshold:.2f})"},
            {"y": config.mar_threshold, "Threshold": f"MAR Max ({config.mar_threshold:.2f})"},
        ]
    )
    rules = (
        alt.Chart(rules_df)
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.1)
        .encode(
            y="y:Q",
            color=alt.Color(
                "Threshold:N",
                scale=alt.Scale(
                    domain=[f"EAR Min ({config.ear_threshold:.2f})", f"MAR Max ({config.mar_threshold:.2f})"],
                    range=["#dc2626", "#d97706"],
                ),
                legend=None,
            ),
        )
    )

    return (
        alt.layer(lines, rules)
        .properties(height=210)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
    )
