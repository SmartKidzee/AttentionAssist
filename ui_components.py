"""Restrained, professional UI styling and telemetry components for Streamlit."""

from html import escape
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from drowsiness_detector.config import DetectorConfig


def inject_custom_css() -> None:
    """Apply clean, understated dark-slate styling without visual clutter."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }

        #MainMenu, footer {visibility: hidden;}

        section[data-testid="stSidebar"] {
            background-color: #0e131d;
            border-right: 1px solid #1e293b;
        }

        .pro-header {
            padding-bottom: 0.9rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid #1e293b;
        }
        .pro-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #f8fafc;
        }
        .pro-header p {
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #94a3b8;
        }

        .pro-card {
            background-color: #121824;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.75rem;
        }
        .pro-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .pro-value-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
        }
        .pro-value {
            font-variant-numeric: tabular-nums;
            font-size: 1.45rem;
            font-weight: 600;
            color: #f8fafc;
        }
        .pro-tag {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
        }
        .tag-ok { color: #34d399; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.25); }
        .tag-warn { color: #fbbf24; background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.25); }
        .tag-danger { color: #f87171; background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.3); }
        .tag-muted { color: #94a3b8; background: rgba(148, 163, 184, 0.10); border: 1px solid rgba(148, 163, 184, 0.2); }

        .pro-track {
            position: relative;
            height: 6px;
            border-radius: 999px;
            background: #1e293b;
            margin-top: 0.6rem;
        }
        .pro-fill {
            height: 100%;
            border-radius: 999px;
        }
        .pro-marker {
            position: absolute;
            top: -3px;
            width: 2px;
            height: 12px;
            background: #e2e8f0;
        }
        .pro-scale {
            display: flex;
            justify-content: space-between;
            font-size: 0.7rem;
            color: #64748b;
            margin-top: 0.3rem;
            font-variant-numeric: tabular-nums;
        }

        .pro-status {
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.8rem;
            border-left-width: 4px;
            border-left-style: solid;
            background-color: #121824;
            border-top: 1px solid #1e293b;
            border-right: 1px solid #1e293b;
            border-bottom: 1px solid #1e293b;
        }
        .st-ok { border-left-color: #10b981; }
        .st-warn { border-left-color: #f59e0b; }
        .st-danger { border-left-color: #ef4444; }
        .st-idle { border-left-color: #64748b; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean, consistent page header."""
    st.markdown(
        f"""
        <div class="pro-header">
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(status: str, face_detected: bool, subtitle: str = "") -> None:
    """Render a clean status callout with left accent bar."""
    upper = status.upper()
    if not face_detected and upper in ("NO FACE", "WAITING"):
        cls = "st-idle"
        label = "Waiting for Camera" if upper == "WAITING" else "No Face Detected"
        desc = subtitle or "Ensure the driver's face is visible and well-lit."
    elif "DROWSY" in upper:
        cls = "st-danger"
        label = "Drowsiness Detected" if upper == "DROWSY" else "Drowsiness & Yawning Detected"
        desc = subtitle or "Sustained eye closure measured below EAR threshold."
    elif "YAWNING" in upper:
        cls = "st-warn"
        label = "Yawning Detected"
        desc = subtitle or "Mouth opening measured above MAR threshold."
    else:
        cls = "st-ok"
        label = "Attentive"
        desc = subtitle or "Eye and mouth fatigue metrics are within normal range."

    st.markdown(
        f"""
        <div class="pro-status {cls}">
            <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:#94a3b8;">Current State</div>
            <div style="font-size:1.15rem; font-weight:600; color:#f8fafc; margin-top:2px;">{escape(label)}</div>
            <div style="font-size:0.84rem; color:#94a3b8; margin-top:2px;">{escape(desc)}</div>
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
    """Render a numeric metric card with a simple threshold bar."""
    pct = max(0.0, min(100.0, (value / max_scale) * 100.0))
    thresh_pct = max(0.0, min(100.0, (threshold / max_scale) * 100.0))

    if not face_detected:
        tag_cls, tag_text, fill_color = "tag-muted", "No Face", "#64748b"
    elif low_is_alert:
        is_bad = value < threshold
        tag_cls = "tag-danger" if is_bad else "tag-ok"
        tag_text = "Closed" if is_bad else "Open"
        fill_color = "#ef4444" if is_bad else "#10b981"
    else:
        is_bad = value > threshold
        tag_cls = "tag-warn" if is_bad else "tag-ok"
        tag_text = "Yawning" if is_bad else "Normal"
        fill_color = "#f59e0b" if is_bad else "#3b82f6"

    comparator = "Min" if low_is_alert else "Max"
    st.markdown(
        f"""
        <div class="pro-card">
            <div class="pro-label">{escape(label)}</div>
            <div class="pro-value-row">
                <span class="pro-value">{value:.3f}</span>
                <span class="pro-tag {tag_cls}">{tag_text}</span>
            </div>
            <div class="pro-track">
                <div class="pro-fill" style="width:{pct:.1f}%; background:{fill_color};"></div>
                <div class="pro-marker" style="left:{thresh_pct:.1f}%;"></div>
            </div>
            <div class="pro-scale">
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
    """Render a clean two-column metric card."""
    st.markdown(
        f"""
        <div class="pro-card">
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem;">
                <div>
                    <div class="pro-label">{escape(left_label)}</div>
                    <div class="pro-value" style="font-size:1.3rem;">{escape(left_value)}</div>
                </div>
                <div style="border-left:1px solid #1e293b; padding-left:0.75rem;">
                    <div class="pro-label">{escape(right_label)}</div>
                    <div class="pro-value" style="font-size:1.3rem;">{escape(right_value)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_fatigue_chart(history: List[Dict[str, float]], config: DetectorConfig) -> alt.LayerChart:
    """Build a clean Altair line chart plotting EAR & MAR against thresholds."""
    df = pd.DataFrame(history)
    melted = df.melt(id_vars=["step"], value_vars=["EAR", "MAR"], var_name="Metric", value_name="Value")

    lines = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("step:Q", title="Sample", axis=alt.Axis(grid=False, labelColor="#94a3b8", titleColor="#94a3b8")),
            y=alt.Y(
                "Value:Q",
                scale=alt.Scale(domain=[0, 1.0]),
                axis=alt.Axis(gridColor="#1e293b", labelColor="#94a3b8", titleColor="#94a3b8"),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["EAR", "MAR"], range=["#10b981", "#3b82f6"]),
                legend=alt.Legend(orient="top", title=None, labelColor="#cbd5e1"),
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
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.0)
        .encode(
            y="y:Q",
            color=alt.Color(
                "Threshold:N",
                scale=alt.Scale(
                    domain=[f"EAR Min ({config.ear_threshold:.2f})", f"MAR Max ({config.mar_threshold:.2f})"],
                    range=["#ef4444", "#f59e0b"],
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
