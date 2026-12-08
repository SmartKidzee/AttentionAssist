"""Home page: Clean project overview, architecture summary, metrics, and navigation."""

import streamlit as st

from app_state import get_active_config, get_event_logger
from ui_components import render_counter_pair, render_page_header


def render() -> None:
    render_page_header(
        "Driver Drowsiness Detection System",
        "Real-time computer vision fatigue monitor using OpenCV and MediaPipe Face Mesh.",
    )

    config, _, muted = get_active_config()
    events = get_event_logger().read_recent_events(limit=500)
    drowsy_count = sum(1 for e in events if "DROWSY" in e.get("status", ""))
    yawn_count = sum(1 for e in events if "YAWN" in e.get("status", ""))

    # Top overview summary
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_counter_pair("EAR Threshold", f"{config.ear_threshold:.2f}", "Eye Streak", f"{config.ear_consec_frames} frames")
    with c2:
        render_counter_pair("MAR Threshold", f"{config.mar_threshold:.2f}", "Yawn Streak", f"{config.mar_consec_frames} frames")
    with c3:
        render_counter_pair("Logged Events", str(len(events)), "Drowsy / Yawn", f"{drowsy_count} / {yawn_count}")

    st.markdown("#### System Architecture")
    arch1, arch2, arch3 = st.columns(3, gap="medium")
    with arch1:
        with st.container(border=True):
            st.markdown("**1. Facial Landmark Extraction**")
            st.caption(
                "MediaPipe Face Mesh extracts 468 normalized facial landmarks per frame, isolating left eye, right eye, and inner lip contours."
            )
    with arch2:
        with st.container(border=True):
            st.markdown("**2. Geometric Fatigue Metrics**")
            st.caption(
                "Computes Eye Aspect Ratio (EAR) to detect eyelid closure and Mouth Aspect Ratio (MAR) to identify yawning."
            )
    with arch3:
        with st.container(border=True):
            st.markdown("**3. Temporal Filtering & Alerts**")
            st.caption(
                "Requires consecutive frame streaks in video mode to prevent blink false positives, triggers audio/visual alerts, and logs events to CSV."
            )

    st.markdown("#### Metric Definitions")
    col_eq1, col_eq2 = st.columns(2, gap="medium")
    with col_eq1:
        with st.container(border=True):
            st.markdown("**Eye Aspect Ratio (EAR)**")
            st.latex(r"\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}")
            st.caption(
                f"Alert eyes typically measure 0.26–0.35. Values below **{config.ear_threshold:.2f}** "
                f"sustained for **{config.ear_consec_frames}** frames trigger a drowsiness alert."
            )
    with col_eq2:
        with st.container(border=True):
            st.markdown("**Mouth Aspect Ratio (MAR)**")
            st.latex(r"\text{MAR} = \frac{\|p_{82}-p_{87}\| + \|p_{13}-p_{14}\| + \|p_{312}-p_{317}\|}{3 \cdot \|p_{78}-p_{308}\|}")
            st.caption(
                f"Closed or speaking lips stay below 0.35. Values above **{config.mar_threshold:.2f}** "
                f"sustained for **{config.mar_consec_frames}** frames trigger a yawning alert."
            )

    st.markdown("#### Workspace Modules")
    pages = st.session_state.get("_pages", {})
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        with st.container(border=True):
            st.markdown("**Live Webcam**")
            st.caption("Local zero-buffering camera, cloud WebRTC, and snapshot capture.")
            if "live" in pages:
                st.page_link(pages["live"], label="Open Live Monitor", icon=":material/videocam:")
    with m2:
        with st.container(border=True):
            st.markdown("**Image Inspection**")
            st.caption("Upload single or batch driver photos for instant evaluation.")
            if "image" in pages:
                st.page_link(pages["image"], label="Open Image Demo", icon=":material/image:")
    with m3:
        with st.container(border=True):
            st.markdown("**Video Analysis**")
            st.caption("Process recorded clips with EAR/MAR timeline charts.")
            if "video" in pages:
                st.page_link(pages["video"], label="Open Video Analysis", icon=":material/movie:")
    with m4:
        with st.container(border=True):
            st.markdown("**Event Logs**")
            st.caption("Inspect historical detections and export CSV audit logs.")
            if "logs" in pages:
                st.page_link(pages["logs"], label="Open Event Logs", icon=":material/table_chart:")

    if muted:
        st.info("Audio alerts are currently muted in the sidebar.")
