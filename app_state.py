"""Shared cached resources, audio WAV helpers, and uncluttered sidebar controls."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from app import fit_image_for_processing
from drowsiness_detector.alerts import build_wav_bytes
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.event_logger import EventLogger

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"

PRESETS: Dict[str, Tuple[float, int, float, int]] = {
    "Standard (Recommended)": (0.23, 18, 0.55, 12),
    "Strict (High Sensitivity)": (0.25, 12, 0.50, 8),
    "Relaxed (Demo)": (0.20, 24, 0.62, 16),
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


def decode_uploaded_image(file_bytes: bytes) -> Optional[np.ndarray]:
    """Decode uploaded image bytes into a bounded BGR numpy array."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return fit_image_for_processing(frame)


def encode_png_bytes(frame_bgr: np.ndarray) -> bytes:
    """Encode an annotated BGR frame into PNG bytes for download."""
    ok, encoded = cv2.imencode(".png", frame_bgr)
    return encoded.tobytes() if ok else b""


def play_browser_alert(event_type: str, muted: bool) -> None:
    """Play synthesized audio chime in the browser if unmuted."""
    if muted:
        return
    wavs = get_alert_wavs()
    st.audio(wavs.get(event_type, wavs["DROWSY"]), format="audio/wav", autoplay=True)


def _apply_preset_to_session() -> None:
    preset_name = st.session_state.get("preset_choice", "Standard (Recommended)")
    ear, ear_f, mar, mar_f = PRESETS[preset_name]
    st.session_state["ear_threshold"] = ear
    st.session_state["ear_frames"] = ear_f
    st.session_state["mar_threshold"] = mar
    st.session_state["mar_frames"] = mar_f


def get_active_config() -> Tuple[DetectorConfig, bool, bool]:
    """Read sidebar calibration state and return (DetectorConfig, mirror, muted)."""
    st.session_state.setdefault("ear_threshold", 0.23)
    st.session_state.setdefault("ear_frames", 18)
    st.session_state.setdefault("mar_threshold", 0.55)
    st.session_state.setdefault("mar_frames", 12)
    st.session_state.setdefault("mirror_cam", True)
    st.session_state.setdefault("mute_audio", False)

    config = DetectorConfig(
        ear_threshold=float(st.session_state["ear_threshold"]),
        mar_threshold=float(st.session_state["mar_threshold"]),
        ear_consec_frames=int(st.session_state["ear_frames"]),
        mar_consec_frames=int(st.session_state["mar_frames"]),
        audio_enabled=not bool(st.session_state["mute_audio"]),
        log_dir=LOG_DIR,
    )
    return config, bool(st.session_state["mirror_cam"]), bool(st.session_state["mute_audio"])


def render_sidebar_controls() -> Tuple[DetectorConfig, bool, bool]:
    """Render clean, compact detector controls in the sidebar."""
    get_active_config()

    st.sidebar.markdown("#### Settings")
    st.sidebar.selectbox(
        "Detection Sensitivity",
        list(PRESETS.keys()),
        key="preset_choice",
        on_change=_apply_preset_to_session,
    )
    st.sidebar.toggle("Mirror Camera", key="mirror_cam")
    st.sidebar.toggle("Mute Audio Alerts", key="mute_audio")

    with st.sidebar.expander("Fine-Tune Thresholds", expanded=False):
        st.slider(
            "EAR Threshold",
            min_value=0.15,
            max_value=0.32,
            step=0.01,
            key="ear_threshold",
        )
        st.slider(
            "Closed-Eye Frames",
            min_value=3,
            max_value=35,
            step=1,
            key="ear_frames",
        )
        st.slider(
            "MAR Threshold",
            min_value=0.35,
            max_value=0.85,
            step=0.01,
            key="mar_threshold",
        )
        st.slider(
            "Yawn Frames",
            min_value=3,
            max_value=30,
            step=1,
            key="mar_frames",
        )

    return get_active_config()
