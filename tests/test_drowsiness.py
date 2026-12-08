"""Unit, FastAPI REST, and WebSocket integration tests."""

from pathlib import Path
from types import SimpleNamespace

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app import analyze_image_file, collect_image_paths, fit_image_for_processing
from drowsiness_detector.alerts import AlertManager, build_wav_bytes
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.metrics import calculate_ear, calculate_mar
from drowsiness_detector.visualizer import draw_overlay
import server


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
    assert calculate_ear([(5, 5)] * 6) == 0.0


def test_calculate_mar_closed_vs_yawning():
    landmarks = _make_blank_landmarks()
    landmarks[78] = SimpleNamespace(x=0.4, y=0.7, z=0.0)
    landmarks[308] = SimpleNamespace(x=0.6, y=0.7, z=0.0)

    for upper, lower in ((82, 87), (13, 14), (312, 317)):
        landmarks[upper] = SimpleNamespace(x=0.5, y=0.695, z=0.0)
        landmarks[lower] = SimpleNamespace(x=0.5, y=0.705, z=0.0)
    assert calculate_mar(landmarks, 100, 100) == pytest.approx(0.05, rel=1e-3)

    for upper, lower in ((82, 87), (13, 14), (312, 317)):
        landmarks[upper] = SimpleNamespace(x=0.5, y=0.63, z=0.0)
        landmarks[lower] = SimpleNamespace(x=0.5, y=0.77, z=0.0)
    assert calculate_mar(landmarks, 100, 100) == pytest.approx(0.70, rel=1e-3)


def test_detector_temporal_hysteresis_and_single_image_mode():
    config = DetectorConfig(ear_threshold=0.23, ear_consec_frames=3, mar_threshold=0.55, mar_consec_frames=2)
    with DrowsinessDetector(config) as detector:
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (False, False)
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (False, False)
        assert detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.10, single_image=False) == (False, False)
        assert detector.total_drowsy_events == 0

        detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False)
        detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False)
        assert detector._evaluate_fatigue_state(avg_ear=0.15, mar=0.10, single_image=False) == (True, False)
        assert detector.total_drowsy_events == 1

        detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.70, single_image=False)
        assert detector._evaluate_fatigue_state(avg_ear=0.30, mar=0.70, single_image=False) == (False, True)
        assert detector.total_yawn_events == 1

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
    assert recent[1]["event_type"] == "DROWSY_DETECTED"


def test_alert_manager_mute_and_cooldown():
    muted_alerts = AlertManager(enabled=False, cooldown_seconds=10.0)
    assert muted_alerts.trigger("DROWSY") is False
    assert muted_alerts.toggle_mute() is False
    muted_alerts._play_async = lambda samples: None
    assert muted_alerts.trigger("DROWSY") is True
    assert muted_alerts.trigger("DROWSY") is False


def test_visualizer_and_image_pipeline(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    sample = np.full((360, 480, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    config = DetectorConfig(audio_enabled=False, log_dir=tmp_path / "logs", output_dir=tmp_path / "output")
    alerts = AlertManager(enabled=False)
    event_logger = EventLogger(config.log_dir)

    with DrowsinessDetector(config) as detector:
        annotated, analysis, saved_path = analyze_image_file(
            img_path, detector, config, alerts, event_logger, save_output=True
        )

    assert annotated.shape == sample.shape
    assert analysis.status == "NO FACE"
    assert saved_path is not None and saved_path.exists()
    assert collect_image_paths(tmp_path) == [img_path]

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
    assert build_wav_bytes("DROWSY")[:4] == b"RIFF"
    assert build_wav_bytes("YAWNING")[:4] == b"RIFF"


def test_fastapi_endpoints_and_websocket(tmp_path: Path, monkeypatch):
    test_logger = EventLogger(tmp_path / "logs")
    monkeypatch.setattr(server, "event_logger", test_logger)

    client = TestClient(server.app)

    assert client.get("/health").json() == {"status": "ok"}
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "VigilDrive" in index_res.text

    # Test image upload endpoint
    sample = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok, png_buf = cv2.imencode(".png", sample)
    assert ok
    img_res = client.post(
        "/api/analyze-image",
        files={"file": ("test.png", png_buf.tobytes(), "image/png")},
        data={"ear_threshold": "0.23", "mar_threshold": "0.55"},
    )
    assert img_res.status_code == 200
    payload = img_res.json()
    assert payload["status"] == "NO FACE"
    assert payload["annotated_image"].startswith("data:image/png;base64,")

    # Test client event logging endpoint (used by browser GPU FaceLandmarker)
    evt_res = client.post(
        "/api/events",
        json={
            "source": "webcam:gpu",
            "event_type": "DROWSY_DETECTED",
            "ear": 0.17,
            "mar": 0.22,
            "status": "DROWSY",
            "details": "streak=18",
        },
    )
    assert evt_res.status_code == 200
    assert evt_res.json()["status"] == "logged"

    # Test logs endpoint
    logs_res = client.get("/api/logs")
    assert logs_res.status_code == 200
    assert logs_res.json()["total"] == 2

    # Test WebSocket binary JPEG streaming
    ok_jpg, jpg_buf = cv2.imencode(".jpg", sample)
    assert ok_jpg
    with client.websocket_connect("/ws/detect") as ws:
        ws.send_json({"type": "config", "ear_threshold": 0.22, "mar_threshold": 0.54})
        assert ws.receive_json()["type"] == "config_ack"

        ws.send_bytes(jpg_buf.tobytes())
        telemetry = ws.receive_json()
        assert telemetry["type"] == "telemetry"
        assert telemetry["status"] == "NO FACE"
        assert telemetry["face_detected"] is False
