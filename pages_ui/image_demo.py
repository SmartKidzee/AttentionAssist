"""Image Inspection page: single or batch image upload evaluation."""

from pathlib import Path

import cv2
import streamlit as st

from app_state import (
    decode_uploaded_image,
    encode_png_bytes,
    get_active_config,
    get_event_logger,
    play_browser_alert,
)
from drowsiness_detector.detector import DrowsinessDetector
from drowsiness_detector.visualizer import draw_overlay
from ui_components import (
    render_counter_pair,
    render_metric_gauge,
    render_page_header,
    render_status_card,
)


def render() -> None:
    render_page_header(
        "Image Inspection",
        "Upload single or multiple driver photos to evaluate eye closure (EAR) and yawning (MAR).",
    )
    config, _, muted = get_active_config()

    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Select image files (.jpg, .jpeg, .png, .bmp, .webp)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
        )

    if not uploaded_files:
        st.info("Upload one or more front-facing driver images above to inspect landmarks and fatigue metrics.")
        return

    logger = get_event_logger()
    with DrowsinessDetector(config) as detector:
        for idx, uploaded in enumerate(uploaded_files):
            frame = decode_uploaded_image(uploaded.getvalue())
            if frame is None:
                st.error(f"Could not decode `{uploaded.name}`.")
                continue

            analysis = detector.process_frame(frame, single_image=True)
            annotated = draw_overlay(
                frame,
                analysis,
                config,
                muted=muted,
                source_label=f"IMG: {uploaded.name[:16]}",
            )
            logger.log_event(
                source=f"upload:{uploaded.name}",
                event_type="IMAGE_ANALYSIS",
                ear=analysis.avg_ear,
                mar=analysis.mar,
                status=analysis.status,
            )

            with st.container(border=True):
                st.markdown(f"##### {idx + 1}. `{uploaded.name}`")
                render_status_card(analysis.status, analysis.face_detected)

                if idx == 0:
                    if analysis.is_drowsy:
                        play_browser_alert("DROWSY", muted=muted)
                    elif analysis.is_yawning:
                        play_browser_alert("YAWNING", muted=muted)

                col_orig, col_ann, col_metrics = st.columns([1.15, 1.15, 1.0], gap="medium")
                col_orig.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Original Input",
                    use_container_width=True,
                )
                col_ann.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Landmark Telemetry Overlay",
                    use_container_width=True,
                )
                with col_metrics:
                    render_metric_gauge(
                        "Average EAR",
                        analysis.avg_ear,
                        config.ear_threshold,
                        0.45,
                        True,
                        analysis.face_detected,
                    )
                    render_metric_gauge(
                        "Mouth Aspect Ratio (MAR)",
                        analysis.mar,
                        config.mar_threshold,
                        1.00,
                        False,
                        analysis.face_detected,
                    )
                    render_counter_pair(
                        "Left Eye EAR",
                        f"{analysis.left_ear:.3f}",
                        "Right Eye EAR",
                        f"{analysis.right_ear:.3f}",
                    )
                    png_bytes = encode_png_bytes(annotated)
                    if png_bytes:
                        st.download_button(
                            label="Download Annotated PNG",
                            data=png_bytes,
                            file_name=f"annotated_{Path(uploaded.name).stem}.png",
                            mime="image/png",
                            key=f"dl_{idx}_{uploaded.name}",
                            use_container_width=True,
                        )
