"""Video Analysis page: upload a recorded clip for temporal fatigue tracking."""

from pathlib import Path
import tempfile
from typing import Dict, List

import cv2
import streamlit as st

from app_state import get_active_config, get_event_logger, play_browser_alert
from drowsiness_detector.detector import DrowsinessDetector
from drowsiness_detector.visualizer import draw_overlay
from ui_components import build_fatigue_chart, render_counter_pair, render_page_header


def render() -> None:
    render_page_header(
        "Video Clip Analysis",
        "Evaluate consecutive-frame drowsiness and yawning streaks across a recorded video clip.",
    )
    config, _, muted = get_active_config()

    with st.container(border=True):
        video_file = st.file_uploader(
            "Select a video file (.mp4, .mov, .avi, .mkv)",
            type=["mp4", "mov", "avi", "mkv"],
        )

    if video_file is None:
        st.info("Upload a short video clip above to run full-frame fatigue analysis and export the annotated video.")
        return

    if st.button("Run Video Analysis", type="primary"):
        suffix = Path(video_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(video_file.getvalue())
            in_path = Path(tmp_in.name)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            st.error("Unable to open the uploaded video file.")
            in_path.unlink(missing_ok=True)
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = in_path.with_name(f"{in_path.stem}_annotated.mp4")
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        progress = st.progress(0.0, text="Processing video frames...")
        logger = get_event_logger()
        min_ear = 1.0
        max_mar = 0.0
        sample_alert_frame = None
        processed = 0
        prev_drowsy = False
        prev_yawn = False
        history: List[Dict[str, float]] = []

        try:
            with DrowsinessDetector(config) as detector:
                detector.warmup()
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    processed += 1
                    analysis = detector.process_frame(frame, single_image=False)

                    if analysis.face_detected:
                        min_ear = min(min_ear, analysis.avg_ear)
                        max_mar = max(max_mar, analysis.mar)

                    if processed % 2 == 0 or analysis.is_drowsy or analysis.is_yawning:
                        history.append(
                            {
                                "step": float(processed),
                                "EAR": round(analysis.avg_ear, 4),
                                "MAR": round(analysis.mar, 4),
                            }
                        )

                    if analysis.is_drowsy and not prev_drowsy:
                        logger.log_event(
                            source=f"video:{video_file.name}",
                            event_type="DROWSY_DETECTED",
                            ear=analysis.avg_ear,
                            mar=analysis.mar,
                            status=analysis.status,
                        )
                    if analysis.is_yawning and not prev_yawn:
                        logger.log_event(
                            source=f"video:{video_file.name}",
                            event_type="YAWNING_DETECTED",
                            ear=analysis.avg_ear,
                            mar=analysis.mar,
                            status=analysis.status,
                        )
                    prev_drowsy = analysis.is_drowsy
                    prev_yawn = analysis.is_yawning

                    annotated = draw_overlay(
                        frame,
                        analysis,
                        config,
                        fps=fps,
                        muted=muted,
                        source_label=f"VID: {video_file.name[:14]}",
                    )
                    writer.write(annotated)

                    if sample_alert_frame is None and (analysis.is_drowsy or analysis.is_yawning):
                        sample_alert_frame = annotated.copy()

                    if processed % 10 == 0 or processed == total_frames:
                        progress.progress(
                            min(1.0, processed / float(total_frames)),
                            text=f"Processed {processed}/{total_frames} frames...",
                        )

                drowsy_count = detector.total_drowsy_events
                yawn_count = detector.total_yawn_events
        finally:
            cap.release()
            writer.release()
            in_path.unlink(missing_ok=True)

        progress.empty()

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            render_counter_pair("Frames Processed", str(processed), "Drowsy / Yawn Events", f"{drowsy_count} / {yawn_count}")
        with c2:
            render_counter_pair(
                "Lowest EAR",
                f"{min_ear:.3f}" if min_ear <= 1.0 else "N/A",
                "Peak MAR",
                f"{max_mar:.3f}",
            )

        if drowsy_count > 0:
            play_browser_alert("DROWSY", muted=muted)
        elif yawn_count > 0:
            play_browser_alert("YAWNING", muted=muted)

        if len(history) >= 3:
            with st.container(border=True):
                st.markdown("##### EAR & MAR Timeline")
                st.altair_chart(build_fatigue_chart(history, config), use_container_width=True)

        if sample_alert_frame is not None:
            st.image(
                cv2.cvtColor(sample_alert_frame, cv2.COLOR_BGR2RGB),
                caption="First Detected Fatigue Alert Frame",
                use_container_width=True,
            )

        if out_path.exists():
            st.download_button(
                label="Download Annotated Video (.mp4)",
                data=out_path.read_bytes(),
                file_name=f"annotated_{Path(video_file.name).stem}.mp4",
                mime="video/mp4",
            )
            out_path.unlink(missing_ok=True)
