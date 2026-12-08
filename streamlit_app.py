"""
Production-ready Streamlit Web Application for Driver Drowsiness & Yawning Detection.

Supports:
  1. Live Laptop/Browser Webcam (WebRTC stream + live rolling telemetry + snapshot fallback)
  2. Uploaded Driver Images (single or batch demo with downloadable annotated output)
  3. Uploaded Video Clips (temporal fatigue analysis + timeline chart + downloadable output)
  4. Persistent CSV Event Logs & Analytics
"""

from collections import deque
from pathlib import Path
import tempfile
import threading
import time
from typing import Deque, Dict, List, Optional

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

from app import fit_image_for_processing
from drowsiness_detector.alerts import build_wav_bytes
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.visualizer import draw_overlay
from ui_components import (
    build_fatigue_chart,
    inject_custom_css,
    render_counter_pair,
    render_hero_header,
    render_metric_gauge,
    render_status_card,
)

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
)

PRESETS = {
    "Balanced (Default)": (0.23, 18, 0.55, 12),
    "Strict Highway": (0.25, 12, 0.50, 8),
    "Relaxed Demo": (0.20, 24, 0.62, 16),
}


@st.cache_resource
def get_alert_wavs() -> Dict[str, bytes]:
    """Cache synthesized WAV alert tones across reruns."""
    return {
        "DROWSY": build_wav_bytes("DROWSY"),
        "YAWNING": build_wav_bytes("YAWNING"),
    }


@st.cache_resource
def get_event_logger() -> EventLogger:
    """Shared CSV + application logger."""
    return EventLogger(LOG_DIR)


def _decode_uploaded_image(file_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return fit_image_for_processing(frame)


def _encode_png_bytes(frame_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", frame_bgr)
    return encoded.tobytes() if ok else b""


def _play_browser_alert(event_type: str, muted: bool) -> None:
    if muted:
        return
    wavs = get_alert_wavs()
    wav = wavs.get(event_type, wavs["DROWSY"])
    st.audio(wav, format="audio/wav", autoplay=True)


class DrowsinessVideoProcessor(VideoProcessorBase):
    """Thread-safe WebRTC frame processor running MediaPipe Face Mesh."""

    def __init__(self) -> None:
        self.config = DetectorConfig(log_dir=LOG_DIR)
        self.detector = DrowsinessDetector(self.config)
        self.logger = get_event_logger()
        self.mirror = True
        self.muted = False

        self._lock = threading.Lock()
        self._prev_time = time.perf_counter()
        self._fps = 0.0
        self._frame_idx = 0
        self._prev_drowsy = False
        self._prev_yawn = False
        self._alert_seq = 0
        self._last_alert_type = ""
        self._history: Deque[Dict[str, float]] = deque(maxlen=60)
        self._latest: Dict[str, object] = {
            "face_detected": False,
            "ear": 0.0,
            "mar": 0.0,
            "fps": 0.0,
            "status": "WAITING",
            "drowsy_events": 0,
            "yawn_events": 0,
            "alert_seq": 0,
            "alert_type": "",
        }

    def update_settings(
        self,
        ear_threshold: float,
        mar_threshold: float,
        ear_frames: int,
        mar_frames: int,
        mirror: bool,
        muted: bool,
    ) -> None:
        with self._lock:
            self.config.ear_threshold = ear_threshold
            self.config.mar_threshold = mar_threshold
            self.config.ear_consec_frames = ear_frames
            self.config.mar_consec_frames = mar_frames
            self.mirror = mirror
            self.muted = muted

    def get_snapshot(self) -> Dict[str, object]:
        with self._lock:
            snap = dict(self._latest)
            snap["history"] = list(self._history)
            return snap

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        with self._lock:
            mirror = self.mirror
            muted = self.muted

        if mirror:
            img = cv2.flip(img, 1)

        now = time.perf_counter()
        dt = now - self._prev_time
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)
        self._prev_time = now
        self._frame_idx += 1

        analysis = self.detector.process_frame(img, single_image=False)

        if analysis.is_drowsy and not self._prev_drowsy:
            self._alert_seq += 1
            self._last_alert_type = "DROWSY"
            self.logger.log_event(
                source="webrtc:webcam",
                event_type="DROWSY_DETECTED",
                ear=analysis.avg_ear,
                mar=analysis.mar,
                status=analysis.status,
                details=f"streak={analysis.drowsy_frames}",
            )
        if analysis.is_yawning and not self._prev_yawn:
            self._alert_seq += 1
            self._last_alert_type = "YAWNING"
            self.logger.log_event(
                source="webrtc:webcam",
                event_type="YAWNING_DETECTED",
                ear=analysis.avg_ear,
                mar=analysis.mar,
                status=analysis.status,
                details=f"streak={analysis.yawn_frames}",
            )

        self._prev_drowsy = analysis.is_drowsy
        self._prev_yawn = analysis.is_yawning

        with self._lock:
            if self._frame_idx % 3 == 0 or analysis.is_drowsy or analysis.is_yawning:
                self._history.append(
                    {
                        "step": float(self._frame_idx),
                        "EAR": round(analysis.avg_ear, 4),
                        "MAR": round(analysis.mar, 4),
                    }
                )
            self._latest = {
                "face_detected": analysis.face_detected,
                "ear": analysis.avg_ear,
                "mar": analysis.mar,
                "fps": self._fps,
                "status": analysis.status,
                "drowsy_events": analysis.total_drowsy_events,
                "yawn_events": analysis.total_yawn_events,
                "alert_seq": self._alert_seq,
                "alert_type": self._last_alert_type,
            }

        annotated = draw_overlay(
            img,
            analysis,
            self.config,
            fps=self._fps,
            muted=muted,
            source_label="LIVE WEBCAM",
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def _apply_preset_to_session() -> None:
    preset_name = st.session_state.get("preset_choice", "Balanced (Default)")
    ear, ear_f, mar, mar_f = PRESETS[preset_name]
    st.session_state["ear_threshold"] = ear
    st.session_state["ear_frames"] = ear_f
    st.session_state["mar_threshold"] = mar
    st.session_state["mar_frames"] = mar_f


def render_sidebar() -> tuple:
    """Render branded calibration sidebar with sensitivity presets."""
    st.sidebar.markdown(
        """
        <div style="padding:0.4rem 0 0.8rem 0; border-bottom:1px solid rgba(255,255,255,0.08); margin-bottom:0.8rem;">
            <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.1em; color:#34d399; font-weight:700;">Calibration</div>
            <div style="font-size:1.15rem; font-weight:700; color:#f8fafc;">Detector Controls</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("ear_threshold", 0.23)
    st.session_state.setdefault("ear_frames", 18)
    st.session_state.setdefault("mar_threshold", 0.55)
    st.session_state.setdefault("mar_frames", 12)

    st.sidebar.selectbox(
        "Sensitivity Preset",
        list(PRESETS.keys()),
        key="preset_choice",
        on_change=_apply_preset_to_session,
        help="Quickly switch threshold profiles or fine-tune sliders below.",
    )

    ear_threshold = st.sidebar.slider(
        "EAR Threshold (Eye Closure)",
        min_value=0.15,
        max_value=0.32,
        step=0.01,
        key="ear_threshold",
    )
    ear_frames = st.sidebar.slider(
        "Closed-Eye Streak (Frames)",
        min_value=3,
        max_value=35,
        step=1,
        key="ear_frames",
        help="Ignores brief natural blinks in live video/webcam mode.",
    )
    mar_threshold = st.sidebar.slider(
        "MAR Threshold (Yawning)",
        min_value=0.35,
        max_value=0.85,
        step=0.01,
        key="mar_threshold",
    )
    mar_frames = st.sidebar.slider(
        "Yawn Streak (Frames)",
        min_value=3,
        max_value=30,
        step=1,
        key="mar_frames",
    )

    st.sidebar.divider()
    mirror = st.sidebar.toggle("Mirror Webcam Feed", value=True)
    muted = st.sidebar.toggle("Mute Browser Audio Alerts", value=False)

    with st.sidebar.expander("Metric Guide"):
        st.markdown(
            """
            - **EAR (Eye Aspect Ratio):** Drops below threshold when eyelids close.
            - **MAR (Mouth Aspect Ratio):** Rises above threshold during yawning.
            - **Image Mode:** Evaluates a single frame immediately (great for demos).
            - **Video / Webcam:** Uses consecutive-frame hysteresis to ignore blinks.
            """
        )

    config = DetectorConfig(
        ear_threshold=ear_threshold,
        mar_threshold=mar_threshold,
        ear_consec_frames=ear_frames,
        mar_consec_frames=mar_frames,
        audio_enabled=not muted,
        log_dir=LOG_DIR,
    )
    return config, mirror, muted


def render_webcam_tab(config: DetectorConfig, mirror: bool, muted: bool) -> None:
    col_stream, col_hud = st.columns([1.65, 1.0], gap="large")

    with col_stream:
        with st.container(border=True):
            st.markdown("#### Live Camera Feed")
            st.caption("Click **START** and allow browser camera access to begin real-time face mesh tracking.")
            ctx = webrtc_streamer(
                key="driver-drowsiness-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTC_CONFIG,
                video_processor_factory=DrowsinessVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

    if ctx.video_processor:
        ctx.video_processor.update_settings(
            ear_threshold=config.ear_threshold,
            mar_threshold=config.mar_threshold,
            ear_frames=config.ear_consec_frames,
            mar_frames=config.mar_consec_frames,
            mirror=mirror,
            muted=muted,
        )

    @st.fragment(run_every="1s")
    def _live_telemetry() -> None:
        if not (ctx.state.playing and ctx.video_processor):
            render_status_card(
                "WAITING",
                face_detected=False,
                subtitle="Press START on the camera panel to stream live EAR & MAR metrics.",
            )
            render_metric_gauge("Eye Aspect Ratio (EAR)", 0.0, config.ear_threshold, 0.45, True, False)
            render_metric_gauge("Mouth Aspect Ratio (MAR)", 0.0, config.mar_threshold, 1.00, False, False)
            render_counter_pair("Drowsy Alerts", "0", "Yawn Alerts", "0")
            return

        snap = ctx.video_processor.get_snapshot()
        face_ok = bool(snap["face_detected"])
        ear_val = float(snap["ear"])
        mar_val = float(snap["mar"])
        fps_val = float(snap.get("fps", 0.0))

        render_status_card(str(snap["status"]), face_detected=face_ok)
        render_metric_gauge("Eye Aspect Ratio (EAR)", ear_val, config.ear_threshold, 0.45, True, face_ok)
        render_metric_gauge("Mouth Aspect Ratio (MAR)", mar_val, config.mar_threshold, 1.00, False, face_ok)
        render_counter_pair(
            "Drowsy / Yawns",
            f"{int(snap['drowsy_events'])} / {int(snap['yawn_events'])}",
            "Stream FPS",
            f"{fps_val:.1f}",
        )

        history = snap.get("history", [])
        if isinstance(history, list) and len(history) >= 3:
            st.altair_chart(build_fatigue_chart(history, config), use_container_width=True)

        last_seen_seq = st.session_state.get("last_webrtc_alert_seq", 0)
        current_seq = int(snap["alert_seq"])
        if current_seq > last_seen_seq:
            st.session_state["last_webrtc_alert_seq"] = current_seq
            _play_browser_alert(str(snap["alert_type"]), muted=muted)

    with col_hud:
        _live_telemetry()

    with st.expander("Quick Snapshot Camera (Instant Browser Fallback)"):
        st.caption("Useful on restricted networks or when you want to test a single webcam photo.")
        cam_photo = st.camera_input("Capture webcam frame")
        if cam_photo is not None:
            frame = _decode_uploaded_image(cam_photo.getvalue())
            if frame is not None:
                with DrowsinessDetector(config) as detector:
                    analysis = detector.process_frame(frame, single_image=True)
                annotated = draw_overlay(
                    frame, analysis, config, muted=muted, source_label="CAM SNAPSHOT"
                )
                get_event_logger().log_event(
                    source="camera_input",
                    event_type="SNAPSHOT_ANALYSIS",
                    ear=analysis.avg_ear,
                    mar=analysis.mar,
                    status=analysis.status,
                )
                left_c, right_c = st.columns([1.4, 1.0], gap="large")
                with left_c:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                with right_c:
                    render_status_card(analysis.status, analysis.face_detected)
                    render_metric_gauge("Eye Aspect Ratio (EAR)", analysis.avg_ear, config.ear_threshold, 0.45, True, analysis.face_detected)
                    render_metric_gauge("Mouth Aspect Ratio (MAR)", analysis.mar, config.mar_threshold, 1.00, False, analysis.face_detected)
                if analysis.is_drowsy:
                    _play_browser_alert("DROWSY", muted=muted)
                elif analysis.is_yawning:
                    _play_browser_alert("YAWNING", muted=muted)


def render_image_tab(config: DetectorConfig, muted: bool) -> None:
    with st.container(border=True):
        st.markdown("#### Upload Driver Image(s) for Instant Inspection")
        st.caption("Upload one or multiple front-facing photos to measure eye closure (EAR) and yawning (MAR).")
        uploaded_files = st.file_uploader(
            "Select image files",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    if not uploaded_files:
        st.info("Upload `.jpg`, `.png`, or `.webp` photos above to preview landmarks and fatigue telemetry.")
        return

    logger = get_event_logger()
    with DrowsinessDetector(config) as detector:
        for idx, uploaded in enumerate(uploaded_files):
            frame = _decode_uploaded_image(uploaded.getvalue())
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
                        _play_browser_alert("DROWSY", muted=muted)
                    elif analysis.is_yawning:
                        _play_browser_alert("YAWNING", muted=muted)

                col_orig, col_ann, col_metrics = st.columns([1.15, 1.15, 1.0], gap="medium")
                col_orig.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Original Input",
                    use_container_width=True,
                )
                col_ann.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Face Mesh Telemetry",
                    use_container_width=True,
                )
                with col_metrics:
                    render_metric_gauge(
                        "Avg EAR",
                        analysis.avg_ear,
                        config.ear_threshold,
                        0.45,
                        True,
                        analysis.face_detected,
                    )
                    render_metric_gauge(
                        "Mouth MAR",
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
                    png_bytes = _encode_png_bytes(annotated)
                    if png_bytes:
                        st.download_button(
                            label="Download Annotated PNG",
                            data=png_bytes,
                            file_name=f"annotated_{Path(uploaded.name).stem}.png",
                            mime="image/png",
                            key=f"dl_{idx}_{uploaded.name}",
                            use_container_width=True,
                        )


def render_video_tab(config: DetectorConfig, muted: bool) -> None:
    with st.container(border=True):
        st.markdown("#### Video Clip Fatigue Analysis")
        st.caption("Evaluates temporal eye closure and yawning streaks across an entire video clip.")
        video_file = st.file_uploader(
            "Upload a driver video clip (.mp4, .mov, .avi, .mkv)",
            type=["mp4", "mov", "avi", "mkv"],
            label_visibility="collapsed",
        )

    if video_file is None:
        st.info("Upload a short video clip above to run full-frame fatigue tracking and generate a timeline.")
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

        progress = st.progress(0.0, text="Analyzing video frames...")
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
            _play_browser_alert("DROWSY", muted=muted)
        elif yawn_count > 0:
            _play_browser_alert("YAWNING", muted=muted)

        if len(history) >= 3:
            with st.container(border=True):
                st.markdown("##### Video EAR & MAR Timeline")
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


def render_logs_tab() -> None:
    logger = get_event_logger()
    events = logger.read_recent_events(limit=250)

    drowsy_total = sum(1 for e in events if "DROWSY" in e.get("status", ""))
    yawn_total = sum(1 for e in events if "YAWN" in e.get("status", ""))

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_counter_pair("Total Logged Events", str(len(events)), "Drowsy Detections", str(drowsy_total))
    with c2:
        render_counter_pair("Yawn Detections", str(yawn_total), "Log File", "drowsiness_events.csv")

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
        st.info("No fatigue events logged yet. Test Webcam, Image Demo, or Video Clip to record events.")
        return

    df = pd.DataFrame(events)
    if "ear" in df.columns:
        df["ear"] = pd.to_numeric(df["ear"], errors="coerce")
    if "mar" in df.columns:
        df["mar"] = pd.to_numeric(df["mar"], errors="coerce")

    with st.container(border=True):
        st.markdown("##### Recent Telemetry Audit Trail")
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


def main() -> None:
    st.set_page_config(
        page_title="DriveGuard AI | Driver Drowsiness Detection",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    render_hero_header()

    config, mirror, muted = render_sidebar()

    tab_webcam, tab_image, tab_video, tab_logs = st.tabs(
        ["📷 Live Webcam", "🖼️ Image Demo", "🎬 Video Clip", "📋 Event Logs"]
    )
    with tab_webcam:
        render_webcam_tab(config, mirror, muted)
    with tab_image:
        render_image_tab(config, muted)
    with tab_video:
        render_video_tab(config, muted)
    with tab_logs:
        render_logs_tab()


if __name__ == "__main__":
    main()
