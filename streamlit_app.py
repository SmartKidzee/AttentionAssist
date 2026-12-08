"""
Production-ready Streamlit Web Application for Driver Drowsiness & Yawning Detection.

Supports:
  1. Live Laptop/Browser Webcam (real-time WebRTC stream + instant snapshot fallback)
  2. Uploaded Driver Images (single or batch demo with downloadable annotated output)
  3. Uploaded Video Clips (temporal fatigue analysis with summary & alert preview)
  4. Persistent CSV Event Logs & Downloadable Audit Trail
"""

from pathlib import Path
import tempfile
import threading
import time
from typing import Dict, Optional

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

from app import fit_image_for_processing
from drowsiness_detector.alerts import build_wav_bytes
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.visualizer import draw_overlay

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
)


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


def _render_status_banner(analysis: FrameAnalysis) -> None:
    if not analysis.face_detected:
        st.warning("No face detected. Ensure driver face is clearly visible and well-lit.")
    elif analysis.is_drowsy and analysis.is_yawning:
        st.error("CRITICAL ALERT: Drowsiness AND Yawning detected!")
    elif analysis.is_drowsy:
        st.error("DROWSINESS ALERT: Eyes closed below EAR threshold!")
    elif analysis.is_yawning:
        st.warning("FATIGUE ALERT: Yawning detected above MAR threshold!")
    else:
        st.success("DRIVER ALERT: Eyes open and no yawning detected.")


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
        self._prev_drowsy = False
        self._prev_yawn = False
        self._alert_seq = 0
        self._last_alert_type = ""
        self._latest: Dict[str, object] = {
            "face_detected": False,
            "ear": 0.0,
            "mar": 0.0,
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
            return dict(self._latest)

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
            self._latest = {
                "face_detected": analysis.face_detected,
                "ear": analysis.avg_ear,
                "mar": analysis.mar,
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


def render_sidebar() -> tuple:
    """Render shared detector settings in the Streamlit sidebar."""
    st.sidebar.header("Detection Settings")
    ear_threshold = st.sidebar.slider(
        "EAR Threshold (Eye Closure)",
        min_value=0.15,
        max_value=0.32,
        value=0.23,
        step=0.01,
        help="Eyes with Eye Aspect Ratio below this value are marked closed.",
    )
    ear_frames = st.sidebar.slider(
        "Consecutive Closed-Eye Frames (Video)",
        min_value=3,
        max_value=35,
        value=18,
        step=1,
        help="Prevents normal blinks from triggering false drowsiness alerts.",
    )
    mar_threshold = st.sidebar.slider(
        "MAR Threshold (Yawning)",
        min_value=0.35,
        max_value=0.85,
        value=0.55,
        step=0.01,
        help="Mouth Aspect Ratio above this value indicates yawning.",
    )
    mar_frames = st.sidebar.slider(
        "Consecutive Yawning Frames (Video)",
        min_value=3,
        max_value=30,
        value=12,
        step=1,
    )

    st.sidebar.divider()
    mirror = st.sidebar.checkbox("Mirror Webcam Feed", value=True)
    muted = st.sidebar.checkbox("Mute Browser Audio Alerts", value=False)

    with st.sidebar.expander("How EAR & MAR Work"):
        st.markdown(
            """
            - **EAR (Eye Aspect Ratio)**: Ratio of vertical eyelid distance to horizontal eye width. Drops sharply when eyes close.
            - **MAR (Mouth Aspect Ratio)**: Ratio of inner-lip vertical opening to mouth width. Spikes during a yawn.
            - **Image Mode**: Flags drowsiness/yawning immediately on a single frame for easy demos.
            - **Live Video Mode**: Requires sustained consecutive frames so normal blinks are ignored.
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
    st.subheader("Real-Time Laptop / Browser Webcam Monitor")
    st.caption(
        "Click **START** below and grant browser camera permission for live MediaPipe Face Mesh tracking."
    )

    col_stream, col_stats = st.columns([2, 1], gap="large")

    with col_stream:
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
            st.info("Stream is idle. Press **START** to monitor live webcam metrics.")
            return

        snap = ctx.video_processor.get_snapshot()
        status = str(snap["status"])
        if "DROWSY" in status:
            st.error(f"Status: {status}")
        elif "YAWNING" in status:
            st.warning(f"Status: {status}")
        elif snap["face_detected"]:
            st.success(f"Status: {status}")
        else:
            st.info(f"Status: {status}")

        m1, m2 = st.columns(2)
        m1.metric("Avg EAR", f"{float(snap['ear']):.3f}")
        m2.metric("MAR", f"{float(snap['mar']):.3f}")
        m3, m4 = st.columns(2)
        m3.metric("Drowsy Events", int(snap["drowsy_events"]))
        m4.metric("Yawn Events", int(snap["yawn_events"]))

        last_seen_seq = st.session_state.get("last_webrtc_alert_seq", 0)
        current_seq = int(snap["alert_seq"])
        if current_seq > last_seen_seq:
            st.session_state["last_webrtc_alert_seq"] = current_seq
            _play_browser_alert(str(snap["alert_type"]), muted=muted)

    with col_stats:
        st.markdown("#### Live Telemetry")
        _live_telemetry()

    with st.expander("Fallback: Quick Browser Camera Snapshot (works behind strict firewalls)"):
        cam_photo = st.camera_input("Capture a webcam snapshot for instant analysis")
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
                _render_status_banner(analysis)
                if analysis.is_drowsy:
                    _play_browser_alert("DROWSY", muted=muted)
                elif analysis.is_yawning:
                    _play_browser_alert("YAWNING", muted=muted)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)


def render_image_tab(config: DetectorConfig, muted: bool) -> None:
    st.subheader("Image Upload Demo (Single or Multiple Photos)")
    uploaded_files = st.file_uploader(
        "Upload driver image(s) to evaluate eye closure & yawning",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info("Upload one or more `.jpg` / `.png` driver images above to test detection.")
        return

    logger = get_event_logger()
    with DrowsinessDetector(config) as detector:
        for idx, uploaded in enumerate(uploaded_files):
            frame = _decode_uploaded_image(uploaded.getvalue())
            if frame is None:
                st.error(f"Could not decode image: {uploaded.name}")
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

            st.markdown(f"### {idx + 1}. `{uploaded.name}`")
            _render_status_banner(analysis)

            if idx == 0:
                if analysis.is_drowsy:
                    _play_browser_alert("DROWSY", muted=muted)
                elif analysis.is_yawning:
                    _play_browser_alert("YAWNING", muted=muted)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Status", analysis.status)
            k2.metric("Avg EAR", f"{analysis.avg_ear:.3f}")
            k3.metric("MAR", f"{analysis.mar:.3f}")
            k4.metric("Face Found", "Yes" if analysis.face_detected else "No")

            c1, c2 = st.columns(2)
            c1.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption="Original Image",
                use_container_width=True,
            )
            c2.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="Detected Landmarks & Fatigue Status",
                use_container_width=True,
            )

            png_bytes = _encode_png_bytes(annotated)
            if png_bytes:
                st.download_button(
                    label=f"Download Annotated `{uploaded.name}`",
                    data=png_bytes,
                    file_name=f"annotated_{Path(uploaded.name).stem}.png",
                    mime="image/png",
                    key=f"dl_{idx}_{uploaded.name}",
                )
            st.divider()


def render_video_tab(config: DetectorConfig, muted: bool) -> None:
    st.subheader("Video Clip Analysis")
    video_file = st.file_uploader(
        "Upload a driver video clip (.mp4, .mov, .avi, .mkv)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    if video_file is None:
        st.info("Upload a short video clip to run temporal drowsiness & yawn tracking.")
        return

    if st.button("Analyze Uploaded Video", type="primary"):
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
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames Processed", processed)
        c2.metric("Drowsy Events", drowsy_count)
        c3.metric("Yawn Events", yawn_count)
        c4.metric("Lowest EAR / Peak MAR", f"{min_ear:.2f} / {max_mar:.2f}")

        if drowsy_count > 0:
            _play_browser_alert("DROWSY", muted=muted)
        elif yawn_count > 0:
            _play_browser_alert("YAWNING", muted=muted)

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
    st.subheader("Event Logs (`logs/drowsiness_events.csv`)")
    logger = get_event_logger()
    events = logger.read_recent_events(limit=200)

    col_dl, col_clear = st.columns([1, 1])
    if logger.csv_path.exists():
        col_dl.download_button(
            label="Download CSV Event Log",
            data=logger.csv_path.read_bytes(),
            file_name="drowsiness_events.csv",
            mime="text/csv",
        )
    if col_clear.button("Clear Logs"):
        logger.csv_path.unlink(missing_ok=True)
        logger._ensure_csv_header()
        st.rerun()

    if not events:
        st.info("No fatigue events logged yet. Run webcam, image, or video analysis to populate logs.")
        return

    st.dataframe(events, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Driver Drowsiness Detection",
        page_icon="🚗",
        layout="wide",
    )
    st.title("🚗 Driver Drowsiness & Yawning Detection")
    st.caption(
        "Real-time fatigue monitoring powered by **OpenCV** & **MediaPipe Face Mesh** — "
        "Eye Aspect Ratio (EAR) + Mouth Aspect Ratio (MAR)"
    )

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
