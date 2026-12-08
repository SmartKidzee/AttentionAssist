"""Event Logs page: review CSV history and export telemetry."""

import pandas as pd
import streamlit as st

from app_state import get_event_logger
from ui_components import render_counter_pair, render_page_header


def render() -> None:
    render_page_header(
        "Event Logs",
        "Audit trail of drowsiness, yawning, and image inspection events saved to logs/drowsiness_events.csv.",
    )
    logger = get_event_logger()
    events = logger.read_recent_events(limit=250)

    drowsy_total = sum(1 for e in events if "DROWSY" in e.get("status", ""))
    yawn_total = sum(1 for e in events if "YAWN" in e.get("status", ""))

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_counter_pair("Total Events", str(len(events)), "Drowsy Alerts", str(drowsy_total))
    with c2:
        render_counter_pair("Yawn Alerts", str(yawn_total), "Log File", "drowsiness_events.csv")

    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    if logger.csv_path.exists():
        btn_col1.download_button(
            label="Export CSV Logs",
            data=logger.csv_path.read_bytes(),
            file_name="drowsiness_events.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if btn_col2.button("Clear Event History", use_container_width=True):
        logger.csv_path.unlink(missing_ok=True)
        logger._ensure_csv_header()
        st.rerun()

    if not events:
        st.info("No events logged yet. Run Live Webcam, Image Inspection, or Video Analysis to record events.")
        return

    df = pd.DataFrame(events)
    if "ear" in df.columns:
        df["ear"] = pd.to_numeric(df["ear"], errors="coerce")
    if "mar" in df.columns:
        df["mar"] = pd.to_numeric(df["mar"], errors="coerce")

    with st.container(border=True):
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp": st.column_config.TextColumn("Timestamp"),
                "source": st.column_config.TextColumn("Source"),
                "event_type": st.column_config.TextColumn("Event"),
                "ear": st.column_config.NumberColumn("EAR", format="%.3f"),
                "mar": st.column_config.NumberColumn("MAR", format="%.3f"),
                "status": st.column_config.TextColumn("Status"),
                "details": st.column_config.TextColumn("Details"),
            },
        )
