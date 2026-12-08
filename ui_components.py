"""Custom Streamlit UI components, cockpit CSS theme, gauge cards, and Altair charts."""

from html import escape
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from drowsiness_detector.config import DetectorConfig


def inject_custom_css() -> None:
    """Inject automotive cockpit dark-glass CSS over Streamlit base layout."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 12% -5%, rgba(16, 185, 129, 0.12), transparent 60%),
                radial-gradient(800px 420px at 88% -8%, rgba(56, 189, 248, 0.10), transparent 60%),
                #080c14;
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        #MainMenu, footer {visibility: hidden;}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1320 0%, #090d16 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }

        /* Hero banner */
        .dg-hero {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.15rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.78));
            border: 1px solid rgba(255, 255, 255, 0.09);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        }
        .dg-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.28);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .dg-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 8px #10b981;
        }
        .dg-title {
            margin: 0;
            font-size: 1.7rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
            line-height: 1.2;
        }
        .dg-subtitle {
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #94a3b8;
        }
        .dg-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .dg-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: #cbd5e1;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.09);
            padding: 0.42rem 0.75rem;
            border-radius: 10px;
        }

        /* Sleek pill tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: rgba(17, 24, 39, 0.75);
            padding: 0.38rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.07);
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.55rem 1.05rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: #94a3b8;
            border: none !important;
            background: transparent;
            transition: all 0.18s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #f8fafc;
            background: rgba(255, 255, 255, 0.05);
        }
        .stTabs [aria-selected="true"] {
            color: #06281e !important;
            background: linear-gradient(135deg, #34d399, #10b981) !important;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.3);
        }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Telemetry cards */
        .dg-card {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.75rem;
        }
        .dg-card-label {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .dg-card-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
        }
        .dg-mono-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .dg-badge {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.04em;
        }
        .dg-badge-ok {
            color: #34d399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.32);
        }
        .dg-badge-warn {
            color: #fbbf24;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .dg-badge-danger {
            color: #f87171;
            background: rgba(239, 68, 68, 0.16);
            border: 1px solid rgba(239, 68, 68, 0.42);
        }
        .dg-badge-muted {
            color: #94a3b8;
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }

        /* Gauge track with threshold notch */
        .dg-track {
            position: relative;
            height: 8px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            margin-top: 0.65rem;
            overflow: visible;
        }
        .dg-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.2s ease;
        }
        .dg-marker {
            position: absolute;
            top: -3px;
            width: 2px;
            height: 14px;
            background: #f8fafc;
            border-radius: 2px;
            box-shadow: 0 0 6px rgba(255, 255, 255, 0.75);
        }
        .dg-scale-note {
            display: flex;
            justify-content: space-between;
            font-size: 0.7rem;
            color: #64748b;
            margin-top: 0.32rem;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Status hero banner inside tabs */
        .dg-status-box {
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.85rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }
        .dg-status-ok {
            background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #6ee7b7;
        }
        .dg-status-warn {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.42);
            color: #fcd34d;
        }
        .dg-status-danger {
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.5);
            color: #fca5a5;
            animation: dgPulse 1.4s infinite;
        }
        .dg-status-idle {
            background: rgba(148, 163, 184, 0.09);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #cbd5e1;
        }
        @keyframes dgPulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.35); }
            50% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header() -> None:
    """Render branded cockpit header at the top of the dashboard."""
    st.markdown(
        """
        <div class="dg-hero">
            <div>
                <div class="dg-eyebrow"><span class="dg-dot"></span> DriveGuard AI • Cabin Safety</div>
                <h1 class="dg-title">Driver Drowsiness &amp; Fatigue Detection</h1>
                <p class="dg-subtitle">Real-time facial landmark telemetry using OpenCV &amp; MediaPipe Face Mesh</p>
            </div>
            <div class="dg-pills">
                <div class="dg-pill">468-pt Mesh</div>
                <div class="dg-pill">EAR + MAR</div>
                <div class="dg-pill">WebRTC + Demo Upload</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(status: str, face_detected: bool, subtitle: str = "") -> None:
    """Render an animated status pill banner."""
    upper = status.upper()
    if not face_detected and upper in ("NO FACE", "WAITING"):
        cls = "dg-status-idle"
        label = "WAITING FOR FACE" if upper == "WAITING" else "NO FACE DETECTED"
        desc = subtitle or "Position face clearly in front of the camera or upload a front-facing photo."
    elif "DROWSY" in upper:
        cls = "dg-status-danger"
        label = upper
        desc = subtitle or "Sustained eye closure detected below EAR threshold."
    elif "YAWNING" in upper:
        cls = "dg-status-warn"
        label = upper
        desc = subtitle or "Wide mouth opening detected above MAR threshold."
    else:
        cls = "dg-status-ok"
        label = upper
        desc = subtitle or "Driver attentive — eye and mouth metrics within safe range."

    st.markdown(
        f"""
        <div class="dg-status-box {cls}">
            <div>
                <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; opacity:0.8;">Driver State</div>
                <div style="font-size:1.25rem; font-weight:700; margin-top:2px;">{escape(label)}</div>
                <div style="font-size:0.83rem; opacity:0.88; margin-top:2px;">{escape(desc)}</div>
            </div>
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
    """Render an EAR or MAR gauge card with a visual threshold marker."""
    pct = max(0.0, min(100.0, (value / max_scale) * 100.0))
    thresh_pct = max(0.0, min(100.0, (threshold / max_scale) * 100.0))

    if not face_detected:
        badge_cls, badge_text, fill_color = "dg-badge-muted", "NO FACE", "#64748b"
    elif low_is_alert:
        is_bad = value < threshold
        badge_cls = "dg-badge-danger" if is_bad else "dg-badge-ok"
        badge_text = "EYES CLOSED" if is_bad else "EYES OPEN"
        fill_color = "#ef4444" if is_bad else "#10b981"
    else:
        is_bad = value > threshold
        badge_cls = "dg-badge-warn" if is_bad else "dg-badge-ok"
        badge_text = "YAWNING" if is_bad else "NORMAL"
        fill_color = "#f59e0b" if is_bad else "#38bdf8"

    comparator = "Min" if low_is_alert else "Max"
    st.markdown(
        f"""
        <div class="dg-card">
            <div class="dg-card-label">{escape(label)}</div>
            <div class="dg-card-row">
                <span class="dg-mono-val">{value:.3f}</span>
                <span class="dg-badge {badge_cls}">{badge_text}</span>
            </div>
            <div class="dg-track">
                <div class="dg-fill" style="width:{pct:.1f}%; background:{fill_color};"></div>
                <div class="dg-marker" style="left:{thresh_pct:.1f}%;"></div>
            </div>
            <div class="dg-scale-note">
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
    """Render a compact two-stat summary card."""
    st.markdown(
        f"""
        <div class="dg-card">
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem;">
                <div>
                    <div class="dg-card-label">{escape(left_label)}</div>
                    <div class="dg-mono-val" style="font-size:1.35rem;">{escape(left_value)}</div>
                </div>
                <div style="border-left:1px solid rgba(255,255,255,0.08); padding-left:0.75rem;">
                    <div class="dg-card-label">{escape(right_label)}</div>
                    <div class="dg-mono-val" style="font-size:1.35rem;">{escape(right_value)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_fatigue_chart(history: List[Dict[str, float]], config: DetectorConfig) -> alt.LayerChart:
    """Build a dark-themed Altair chart plotting EAR & MAR against thresholds."""
    df = pd.DataFrame(history)
    melted = df.melt(id_vars=["step"], value_vars=["EAR", "MAR"], var_name="Metric", value_name="Value")

    lines = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.5, interpolate="monotone")
        .encode(
            x=alt.X("step:Q", title="Sample", axis=alt.Axis(grid=False, labelColor="#94a3b8", titleColor="#94a3b8")),
            y=alt.Y(
                "Value:Q",
                scale=alt.Scale(domain=[0, 1.0]),
                axis=alt.Axis(gridColor="rgba(255,255,255,0.06)", labelColor="#94a3b8", titleColor="#94a3b8"),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["EAR", "MAR"], range=["#10b981", "#38bdf8"]),
                legend=alt.Legend(orient="top", title=None, labelColor="#e2e8f0"),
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
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.2)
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
        .properties(height=220)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
    )
