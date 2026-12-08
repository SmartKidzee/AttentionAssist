"""Main Home Page: Live Driver Drowsiness Monitor."""

from collections import deque
import threading
import time
from typing import Deque, Dict

import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

from app_state import (
    LOG_DIR,
    decode_uploaded_image,
    get_active_config,
    get_event_logger,
    play_browser_alert,
)
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector
from drowsiness_detector.visualizer import draw_overlay
from ui_components import (
    build_fatigue_chart,
    render_counter_pair,
    render_metric_gauge,
    render_page_header,
    render_status_card,
)


class DrowsinessVideoProcessor(VideoProcessorBase):
    """Thread-safe WebRTC frame processor with pre-warmed MediaPipe Face Mesh."""

    def __init__(self) -> None:
        self.config = DetectorConfig(log_dir=LOG_DIR)
        self.detector = DrowsinessDetector(self.config)
        self.detector.warmup()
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
            source_label="WEBCAM",
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def _render_local_camera(config: DetectorConfig, mirror: bool, muted: bool) -> None:
    """Direct OpenCV capture loop for local laptops (zero WebRTC buffering)."""
    st.session_state.setdefault("local_cam_running", False)

    c1, c2, _ = st.columns([1, 1, 2])
    cam_index = c1.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
    if c2.button(
        "Stop Camera" if st.session_state["local_cam_running"] else "Start Camera",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["local_cam_running"] = not st.session_state["local_cam_running"]
        st.rerun()

    col_video, col_hud = st.columns([1.6, 1.0], gap="large")
    frame_slot = col_video.empty()
    hud_slot = col_hud.empty()
    audio_slot = st.empty()

    if not st.session_state["local_cam_running"]:
        with col_video:
            with st.container(border=True):
                st.info("Click **Start Camera** to stream directly from your laptop webcam.")
        with hud_slot.container():
            render_status_card("WAITING", False, "Camera is idle.")
            render_metric_gauge("Eye Aspect Ratio (EAR)", 0.0, config.ear_threshold, 0.45, True, False)
            render_metric_gauge("Mouth Aspect Ratio (MAR)", 0.0, config.mar_threshold, 1.00, False, False)
        return

    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.session_state["local_cam_running"] = False
        st.warning(
            "No local camera device found on this host (expected on cloud servers). "
            "Switch to **Quick Snapshot** or **WebRTC Stream** above."
        )
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    logger = get_event_logger()
    prev_time = time.perf_counter()
    fps = 0.0
    prev_drowsy = False
    prev_yawn = False
    last_audio_ts = 0.0
    frame_idx = 0

    try:
        with DrowsinessDetector(config) as detector:
            detector.warmup()
            while st.session_state.get("local_cam_running", False):
                ok, frame = cap.read()
                if not ok:
                    st.warning("Camera feed disconnected.")
                    st.session_state["local_cam_running"] = False
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = now - prev_time
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                prev_time = now
                frame_idx += 1

                analysis = detector.process_frame(frame, single_image=False)

                if analysis.is_drowsy and not prev_drowsy:
                    logger.log_event(
                        source=f"local_cam:{int(cam_index)}",
                        event_type="DROWSY_DETECTED",
                        ear=analysis.avg_ear,
                        mar=analysis.mar,
                        status=analysis.status,
                        details=f"streak={analysis.drowsy_frames}",
                    )
                if analysis.is_yawning and not prev_yawn:
                    logger.log_event(
                        source=f"local_cam:{int(cam_index)}",
                        event_type="YAWNING_DETECTED",
                        ear=analysis.avg_ear,
                        mar=analysis.mar,
                        status=analysis.status,
                        details=f"streak={analysis.yawn_frames}",
                    )
                prev_drowsy = analysis.is_drowsy
                prev_yawn = analysis.is_yawning

                if (analysis.is_drowsy or analysis.is_yawning) and not muted:
                    if now - last_audio_ts >= config.alert_cooldown_seconds:
                        last_audio_ts = now
                        with audio_slot:
                            play_browser_alert("DROWSY" if analysis.is_drowsy else "YAWNING", muted=False)

                annotated = draw_overlay(
                    frame, analysis, config, fps=fps, muted=muted, source_label="LOCAL CAM"
                )
                frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

                if frame_idx % 4 == 1:
                    with hud_slot.container():
                        render_status_card(analysis.status, analysis.face_detected)
                        render_metric_gauge(
                            "Eye Aspect Ratio (EAR)",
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
                            "Drowsy / Yawns",
                            f"{analysis.total_drowsy_events} / {analysis.total_yawn_events}",
                            "Stream FPS",
                            f"{fps:.1f}",
                        )
    finally:
        cap.release()


def _render_webrtc_camera(config: DetectorConfig, mirror: bool, muted: bool) -> None:
    """Browser WebRTC stream with non-blocking async processing and clean video styling."""
    use_stun = st.checkbox("Use STUN relay (enable for remote/cloud hosting)", value=True)
    rtc_cfg = (
        RTCConfiguration(
            {
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}
                ]
            }
        )
        if use_stun
        else RTCConfiguration({"iceServers": []})
    )

    col_stream, col_hud = st.columns([1.6, 1.0], gap="large")
    with col_stream:
        with st.container(border=True):
            ctx = webrtc_streamer(
                key=f"drowsiness-webrtc-{'stun' if use_stun else 'direct'}",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_cfg,
                video_processor_factory=DrowsinessVideoProcessor,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 640},
                        "height": {"ideal": 480},
                        "frameRate": {"ideal": 20, "max": 30},
                    },
                    "audio": False,
                },
                video_html_attrs={
                    "autoPlay": True,
                    "controls": False,
                    "muted": True,
                    "style": {"width": "100%", "borderRadius": "8px"},
                },
                async_processing=True,
            )
            st.caption(
                "Note: Some corporate/mobile networks block WebRTC UDP traffic. "
                "If video keeps loading, use **Quick Snapshot**."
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
                subtitle="Click START on the camera panel to begin streaming.",
            )
            render_metric_gauge("Eye Aspect Ratio (EAR)", 0.0, config.ear_threshold, 0.45, True, False)
            render_metric_gauge("Mouth Aspect Ratio (MAR)", 0.0, config.mar_threshold, 1.00, False, False)
            render_counter_pair("Drowsy / Yawns", "0 / 0", "Stream FPS", "0.0")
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
            play_browser_alert(str(snap["alert_type"]), muted=muted)

    with col_hud:
        _live_telemetry()


def _render_snapshot_camera(config: DetectorConfig, muted: bool) -> None:
    """Instant browser camera capture that works reliably on every network."""
    col_cam, col_stats = st.columns([1.45, 1.0], gap="large")
    with col_cam:
        with st.container(border=True):
            cam_photo = st.camera_input("Capture a driver photo from webcam")

    if cam_photo is None:
        with col_stats:
            render_status_card("WAITING", False, "Take a snapshot to check EAR and MAR instantly.")
            render_metric_gauge("Eye Aspect Ratio (EAR)", 0.0, config.ear_threshold, 0.45, True, False)
            render_metric_gauge("Mouth Aspect Ratio (MAR)", 0.0, config.mar_threshold, 1.00, False, False)
        return

    frame = decode_uploaded_image(cam_photo.getvalue())
    if frame is None:
        st.error("Unable to decode captured frame.")
        return

    with DrowsinessDetector(config) as detector:
        analysis = detector.process_frame(frame, single_image=True)
    annotated = draw_overlay(frame, analysis, config, muted=muted, source_label="SNAPSHOT")
    get_event_logger().log_event(
        source="camera_input",
        event_type="SNAPSHOT_ANALYSIS",
        ear=analysis.avg_ear,
        mar=analysis.mar,
        status=analysis.status,
    )

    with col_cam:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Landmarks", use_container_width=True)
    with col_stats:
        render_status_card(analysis.status, analysis.face_detected)
        render_metric_gauge("Eye Aspect Ratio (EAR)", analysis.avg_ear, config.ear_threshold, 0.45, True, analysis.face_detected)
        render_metric_gauge("Mouth Aspect Ratio (MAR)", analysis.mar, config.mar_threshold, 1.00, False, analysis.face_detected)

    if analysis.is_drowsy:
        play_browser_alert("DROWSY", muted=muted)
    elif analysis.is_yawning:
        play_browser_alert("YAWNING", muted=muted)


def render() -> None:
    render_page_header(
        "Driver Drowsiness Monitor",
        "Real-time eye closure (EAR) and yawning (MAR) detection with instant alerts.",
    )
    config, mirror, muted = get_active_config()

    mode = st.radio(
        "Camera Source",
        [
            "Quick Snapshot (Browser)",
            "Direct Camera (Local Laptop)",
            "WebRTC Stream",
        ],
        horizontal=True,
    )
    st.divider()

    if mode.startswith("Quick Snapshot"):
        _render_snapshot_camera(config, muted)
    elif mode.startswith("Direct Camera"):
        _render_local_camera(config, mirror, muted)
    else:
        _render_webrtc_camera(config, mirror, muted)
