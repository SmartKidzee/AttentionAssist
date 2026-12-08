"""
Driver Drowsiness Detection — Multi-Page Streamlit Application Entry Point.

Pages:
  - Overview (Project summary, architecture, metrics, quick links)
  - Live Webcam (Local OpenCV stream, Browser WebRTC, Camera Snapshot)
  - Image Inspection (Single or batch image upload demo)
  - Video Analysis (Recorded clip temporal fatigue analysis)
  - Event Logs (Persistent CSV history & export)
"""

import streamlit as st

from app_state import render_sidebar_controls
from pages_ui import event_logs, image_demo, live_monitor, overview, video_analysis
from ui_components import inject_custom_css


def main() -> None:
    st.set_page_config(
        page_title="Driver Drowsiness Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    pages = {
        "overview": st.Page(
            overview.render,
            title="Project Overview",
            icon=":material/home:",
            url_path="overview",
            default=True,
        ),
        "live": st.Page(
            live_monitor.render,
            title="Live Webcam",
            icon=":material/videocam:",
            url_path="live-webcam",
        ),
        "image": st.Page(
            image_demo.render,
            title="Image Inspection",
            icon=":material/image:",
            url_path="image-inspection",
        ),
        "video": st.Page(
            video_analysis.render,
            title="Video Analysis",
            icon=":material/movie:",
            url_path="video-analysis",
        ),
        "logs": st.Page(
            event_logs.render,
            title="Event Logs",
            icon=":material/table_chart:",
            url_path="event-logs",
        ),
    }
    st.session_state["_pages"] = pages

    current_page = st.navigation(
        {
            "Overview": [pages["overview"]],
            "Detection": [pages["live"], pages["image"], pages["video"]],
            "Telemetry": [pages["logs"]],
        }
    )

    if current_page != pages["live"]:
        st.session_state["local_cam_running"] = False

    render_sidebar_controls()
    current_page.run()


if __name__ == "__main__":
    main()
