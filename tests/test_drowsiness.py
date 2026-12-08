"""Unit and integration tests for the Driver Drowsiness Detection system."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app import analyze_image_file, collect_image_paths, fit_image_for_processing
from drowsiness_detector.alerts import AlertManager, build_wav_bytes
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.metrics import calculate_ear, calculate_mar
from drowsiness_detector.visualizer import draw_overlay
import app_state
from pages_ui import event_logs, image_demo, live_monitor, overview, video_analysis
import streamlit_app
import ui_components


def _make_blank_landmarks(count: int = 468):
    return [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(count)]


def test_calculate_ear_open_vs_closed():
    open_eye = [(0, 0), (2, 3), (6, 3), (8, 0), (6, -3), (2, -3)]
    closed_eye = [(0, 0), (2, 0.3), (6, 0.3), (8, 0), (6, -0.3), (2, -0.3)]

    assert calculate_ear(open_eye) == pytest.approx(0.75, rel=1e-3)
    assert calculate_ear(closed_eye) == pytest.approx(0.075, rel=1e-3)
    assert calculate_ear(closed_eye) < 0.23 < calculate_ear(open_eye)


def test_calculate_ear_validation_and_zero_width():
    with pytest.raises(ValueError):
        calculate_ear([(0, 0), (1, 1)])

    collapsed = [(5, 5)] * 6
    assert calculate_ear(collapsed) == 0.0


def test_calculate_mar_closed_vs_yawning():
    landmarks = _make_blank_landmarks()
    # Horizontal mouth corners: 78 (left=0.4), 308 (right=0.6) -> width 0.2 in normalized coords
    landmarks[78] = SimpleNamespace(x=0.4, y=0.7, z=0.0)
    landmarks[308] = SimpleNamespace(x=0.6, y=0.7, z=0.0)

    # Closed mouth: small vertical gap (0.01) -> MAR ~ 0.05
    for upper, lower in ((82, 87), (13, 14), (312, 317)):
        landmarks[upper] = SimpleNamespace(x=0.5, y=0.695, z=0.0)
        landmarks[lower] = SimpleNamespace(x=0.5, y=0.705, z=0.0)
    assert calculate_mar(landmarks, 100, 100) == pytest.approx(0.05, rel=1e-3)

    # Wide open yawn: vertical gap 0.14 -> MAR ~ 0.70
    for upper, lower in ((82, 87), (13, 14), (312, 317)):
        landmarks[upper] = SimpleNamespace(x=0.5, y=0.63, z=0.0)
        landmarks[lower] = SimpleNamespace(x=0.5, y=0.77, z=0.0)
    assert calculate_mar(landmarks, 100, 100) == pytest.approx(0.70, rel=1e-3)


def test_detector_temporal_hysteresis_and_single_image_mode():
    config = DetectorConfig(ear_threshold=0.23, ear_consec_frames=3, mar_threshold=0.55, mar_consec_frames=2)
    with DrowsinessDetector(config) as detector:
        # Short 2-frame blink should NOT trigger drowsiness
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (False, False)
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (False, False)
        # Reopening eyes resets streak
        assert detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.10, single_image=False) == (False, False)
        assert detector.total_drowsy_events == 0

        # Sustained 3-frame closure triggers drowsiness once
        detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False)
        detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False)
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (True, False)
        assert detector.total_drowsy_events == 1

        # Sustained 2-frame yawn triggers yawning
        detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.70, single_image=False)
        assert detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.70, single_image=False) == (False, True)
        assert detector.total_yawn_events == 1

        # Single-image mode triggers immediately without streak
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.75, single_image=True) == (True, True)


def test_detector_no_face_on_blank_frame():
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    with DrowsinessDetector() as detector:
        result = detector.process_frame(blank, single_image=True)
    assert result.face_detected is False
    assert result.status == "NO FACE"


def test_event_logger_round_trip(tmp_path: Path):
    logger = EventLogger(log_dir=tmp_path / "logs")
    logger.log_event("WEBCAM:0", "DROWSY_DETECTED", ear=0.182, mar=0.21, status="DROWSY", details="streak=18")
    logger.log_event("image:test.jpg", "IMAGE_ANALYSIS", ear=0.310, mar=0.68, status="YAWNING")

    recent = logger.read_recent_events(limit=10)
    assert len(recent) == 2
    assert recent[0]["event_type"] == "IMAGE_ANALYSIS"
    assert recent[0]["status"] == "YAWNING"
    assert recent[1]["event_type"] == "DROWSY_DETECTED"


def test_alert_manager_mute_and_cooldown():
    muted_alerts = AlertManager(enabled=False, cooldown_seconds=10.0)
    assert muted_alerts.trigger("DROWSY") is False
    assert muted_alerts.toggle_mute() is False  # now unmuted

    # Disable actual audio hardware call during test by patching _play_async
    muted_alerts._play_async = lambda samples: None
    assert muted_alerts.trigger("DROWSY") is True
    # Second trigger immediately after must be suppressed by cooldown
    assert muted_alerts.trigger("DROWSY") is False


def test_visualizer_and_image_pipeline(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    sample = np.full((360, 480, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    config = DetectorConfig(
        audio_enabled=False,
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "output",
    )
    alerts = AlertManager(enabled=False)
    event_logger = EventLogger(config.log_dir)

    with DrowsinessDetector(config) as detector:
        annotated, analysis, saved_path = analyze_image_file(
            img_path, detector, config, alerts, event_logger, save_output=True
        )

    assert annotated.shape == sample.shape
    assert analysis.status == "NO FACE"
    assert saved_path is not None and saved_path.exists()
    assert len(event_logger.read_recent_events()) == 1
    assert collect_image_paths(tmp_path) == [img_path]

    # Verify visualizer also handles active alert overlays without error
    alert_analysis = FrameAnalysis(
        face_detected=True,
        avg_ear=0.16,
        mar=0.72,
        is_drowsy=True,
        is_yawning=True,
        status="DROWSY + YAWNING",
        left_eye_points=[(100, 100), (110, 95), (120, 95), (130, 100), (120, 105), (110, 105)],
        right_eye_points=[(200, 100), (210, 95), (220, 95), (230, 100), (220, 105), (210, 105)],
        mouth_points=[(140, 200), (155, 190), (170, 200), (155, 220)],
    )
    rendered = draw_overlay(sample, alert_analysis, config, fps=30.0, muted=True)
    assert rendered.shape == sample.shape


def test_fit_image_for_processing_scales_large_images():
    large = np.zeros((2000, 3000, 3), dtype=np.uint8)
    resized = fit_image_for_processing(large, max_side=1080)
    assert max(resized.shape[:2]) == 1080


def test_build_wav_bytes_produces_valid_riff_header():
    drowsy_wav = build_wav_bytes("DROWSY")
    yawn_wav = build_wav_bytes("YAWNING")
    assert drowsy_wav[:4] == b"RIFF"
    assert yawn_wav[:4] == b"RIFF"
    assert len(drowsy_wav) > 1000
    assert len(yawn_wav) > 1000


def test_streamlit_helpers_and_video_processor():
    sample = np.full((240, 320, 3), 100, dtype=np.uint8)
    png_bytes = app_state.encode_png_bytes(sample)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    decoded = app_state.decode_uploaded_image(png_bytes)
    assert decoded is not None and decoded.shape == sample.shape

    processor = live_monitor.DrowsinessVideoProcessor()
    processor.update_settings(
        ear_threshold=0.22,
        mar_threshold=0.55,
        ear_frames=10,
        mar_frames=8,
        mirror=True,
        muted=True,
    )
    av_frame = live_monitor.av.VideoFrame.from_ndarray(sample, format="bgr24")
    out_frame = processor.recv(av_frame)
    assert out_frame.to_ndarray(format="bgr24").shape == sample.shape
    snap = processor.get_snapshot()
    assert snap["status"] == "NO FACE"
    assert isinstance(snap.get("history"), list)
    processor.detector.close()


def test_multipage_modules_expose_render():
    for module in (overview, live_monitor, image_demo, video_analysis, event_logs):
        assert callable(module.render)
    assert callable(streamlit_app.main)


def test_build_fatigue_chart_returns_altair_layer():
    history = [
        {"step": 1.0, "EAR": 0.29, "MAR": 0.14},
        {"step": 2.0, "EAR": 0.21, "MAR": 0.62},
        {"step": 3.0, "EAR": 0.28, "MAR": 0.18},
    ]
    chart = ui_components.build_fatigue_chart(history, DetectorConfig())
    spec = chart.to_dict()
    assert "layer" in spec and len(spec["layer"]) == 2
