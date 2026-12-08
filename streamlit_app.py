"""
Driver Drowsiness Detection — Production Multi-Page Streamlit Application.

Pages:
  - Live Monitor (Default Home: Snapshot, Direct Local Camera, WebRTC Stream)
  - Image Inspection (Upload driver photos for EAR/MAR testing)
  - Video Analysis (Upload recorded clips with timeline & export)
  - Event Logs (CSV audit history & export)
"""

import streamlit as st

from app_state import render_sidebar_controls
from pages_ui import event_logs, image_demo, live_monitor, video_analysis
from ui_components import inject_custom_css


def main() -> None:
    st.set_page_config(
        page_title="Driver Drowsiness Monitor",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    pages = {
        "live": st.Page(
            live_monitor.render,
            title="Live Monitor",
            icon=":material/videocam:",
            url_path="live-monitor",
            default=True,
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

    current_page = st.navigation(
        {
            "Monitoring": [pages["live"], pages["image"], pages["video"]],
            "Records": [pages["logs"]],
        }
    )

    if current_page != pages["live"]:
        st.session_state["local_cam_running"] = False

    render_sidebar_controls()
    current_page.run()


if __name__ == "__main__":
    main()
