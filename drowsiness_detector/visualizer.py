"""OpenCV HUD and facial landmark overlay rendering."""

from typing import Sequence, Tuple
import cv2
import numpy as np

from drowsiness_detector.config import (
    COLOR_CYAN,
    COLOR_DARK_BG,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_WHITE,
    COLOR_YELLOW,
    DetectorConfig,
)
from drowsiness_detector.detector import FrameAnalysis
from drowsiness_detector.metrics import Point2D


def _draw_contour(
    frame: np.ndarray, points: Sequence[Point2D], color: Tuple[int, int, int]
) -> None:
    """Draw a closed polygon contour and landmark vertices."""
    if not points:
        return
    pts = np.array([(int(round(x)), int(round(y))) for x, y in points], dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 2, color, -1, lineType=cv2.LINE_AA)


def _draw_progress_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    ratio: float,
    color: Tuple[int, int, int],
) -> None:
    """Draw a clean horizontal metric bar clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, ratio))
    cv2.rectangle(frame, (x, y), (x + width, y + height), (65, 65, 72), -1)
    fill_w = int(width * clamped)
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (110, 110, 120), 1)


def _status_color(analysis: FrameAnalysis) -> Tuple[int, int, int]:
    if not analysis.face_detected:
        return COLOR_YELLOW
    if analysis.is_drowsy:
        return COLOR_RED
    if analysis.is_yawning:
        return COLOR_YELLOW
    return COLOR_GREEN


def draw_overlay(
    frame_bgr: np.ndarray,
    analysis: FrameAnalysis,
    config: DetectorConfig,
    fps: float = 0.0,
    muted: bool = False,
    source_label: str = "WEBCAM",
) -> np.ndarray:
    """Render facial contours, live EAR/MAR metrics, status banner, and controls."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    accent = _status_color(analysis)

    # Eye and mouth contours
    if analysis.face_detected:
        eye_color = COLOR_RED if analysis.is_drowsy else COLOR_GREEN
        mouth_color = COLOR_YELLOW if analysis.is_yawning else COLOR_CYAN
        _draw_contour(canvas, analysis.left_eye_points, eye_color)
        _draw_contour(canvas, analysis.right_eye_points, eye_color)
        _draw_contour(canvas, analysis.mouth_points, mouth_color)

    # Translucent top-left telemetry panel
    panel_w = min(330, max(240, int(w * 0.36)))
    panel_h = 165
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    cv2.rectangle(canvas, (12, 12), (12 + panel_w, 12 + panel_h), accent, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Status header
    cv2.putText(canvas, f"STATUS: {analysis.status}", (24, 40), font, 0.65, accent, 2, cv2.LINE_AA)

    # EAR metric + bar (scaled to 0.40 max for display)
    cv2.putText(
        canvas,
        f"EAR: {analysis.avg_ear:.3f} (min {config.ear_threshold:.2f})",
        (24, 68),
        font,
        0.5,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )
    _draw_progress_bar(
        canvas,
        24,
        76,
        panel_w - 28,
        10,
        analysis.avg_ear / 0.40,
        COLOR_RED if analysis.avg_ear < config.ear_threshold and analysis.face_detected else COLOR_GREEN,
    )

    # MAR metric + bar (scaled to 1.00 max for display)
    cv2.putText(
        canvas,
        f"MAR: {analysis.mar:.3f} (max {config.mar_threshold:.2f})",
        (24, 110),
        font,
        0.5,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )
    _draw_progress_bar(
        canvas,
        24,
        118,
        panel_w - 28,
        10,
        analysis.mar / 1.00,
        COLOR_YELLOW if analysis.mar > config.mar_threshold and analysis.face_detected else COLOR_CYAN,
    )

    # Counters & metadata
    meta_text = f"Drowsy: {analysis.total_drowsy_events} | Yawns: {analysis.total_yawn_events}"
    if fps > 0:
        meta_text += f" | {fps:.0f} FPS"
    cv2.putText(canvas, meta_text, (24, 152), font, 0.45, COLOR_WHITE, 1, cv2.LINE_AA)

    # Top-right source & audio badge
    badge_text = f"{source_label} | {'MUTED' if muted else 'AUDIO ON'}"
    (tw, _), _ = cv2.getTextSize(badge_text, font, 0.48, 1)
    bx = max(12, w - tw - 28)
    cv2.rectangle(canvas, (bx - 8, 12), (w - 12, 42), COLOR_DARK_BG, -1)
    cv2.putText(canvas, badge_text, (bx, 32), font, 0.48, COLOR_WHITE, 1, cv2.LINE_AA)

    # Alert border & warning banner when drowsy or yawning
    if analysis.is_drowsy or analysis.is_yawning:
        cv2.rectangle(canvas, (3, 3), (w - 4, h - 4), accent, 6)
        banner = "WAKE UP! DROWSINESS DETECTED!" if analysis.is_drowsy else "FATIGUE ALERT: YAWNING DETECTED"
        (bw, bh), _ = cv2.getTextSize(banner, font, 0.72, 2)
        cx = max(12, (w - bw) // 2)
        cy = max(48, h - 48)
        cv2.rectangle(canvas, (cx - 14, cy - bh - 10), (cx + bw + 14, cy + 10), accent, -1)
        cv2.putText(canvas, banner, (cx, cy), font, 0.72, (15, 15, 15), 2, cv2.LINE_AA)

    # Bottom controls hint bar
    hint = "Keys: [I] Image  [W] Webcam  [M] Mute  [S] Save  [R] Reset  [Q] Quit"
    cv2.rectangle(canvas, (0, h - 26), (w, h), COLOR_DARK_BG, -1)
    cv2.putText(canvas, hint, (12, h - 8), font, 0.43, (195, 195, 205), 1, cv2.LINE_AA)

    return canvas
