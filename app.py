"""
Driver Drowsiness Detection - Desktop & Image Demo Application.

Supports:
  1. Live laptop webcam feed (default)
  2. Single image or folder of images (--image <path>)
  3. Recorded video files (--video <path>)
  4. Interactive Tkinter demo launcher (--gui)
"""

import argparse
from datetime import datetime
from pathlib import Path
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from drowsiness_detector.alerts import AlertManager
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.visualizer import draw_overlay

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WINDOW_NAME = "Driver Drowsiness Detection"


def fit_image_for_processing(image_bgr: np.ndarray, max_side: int = 1080) -> np.ndarray:
    """Scale down oversized still images while preserving aspect ratio."""
    h, w = image_bgr.shape[:2]
    largest = max(h, w)
    if largest <= max_side:
        return image_bgr
    scale = max_side / float(largest)
    return cv2.resize(
        image_bgr,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def collect_image_paths(target: Path) -> List[Path]:
    """Return a sorted list of supported image files from a file or directory."""
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Image path does not exist: {target}")


def save_annotated_frame(frame_bgr: np.ndarray, output_dir: Path, prefix: str = "capture") -> Path:
    """Save an annotated BGR frame to the output directory and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = output_dir / f"{prefix}_{stamp}.png"
    cv2.imwrite(str(out_path), frame_bgr)
    return out_path


def _pick_image_via_dialog() -> Optional[Path]:
    """Open a native file dialog to pick an image for instant demo inspection."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select a driver image to analyze",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def analyze_image_file(
    image_path: Path,
    detector: DrowsinessDetector,
    config: DetectorConfig,
    alerts: AlertManager,
    event_logger: EventLogger,
    save_output: bool = True,
) -> Tuple[np.ndarray, FrameAnalysis, Optional[Path]]:
    """Run single-image fatigue analysis, trigger alerts/logging, and annotate image."""
    raw = cv2.imread(str(image_path))
    if raw is None:
        raise ValueError(f"Could not read image file: {image_path}")

    frame = fit_image_for_processing(raw)
    analysis = detector.process_frame(frame, single_image=True)

    if analysis.is_drowsy:
        alerts.trigger("DROWSY")
    elif analysis.is_yawning:
        alerts.trigger("YAWNING")

    event_logger.log_event(
        source=f"image:{image_path.name}",
        event_type="IMAGE_ANALYSIS",
        ear=analysis.avg_ear,
        mar=analysis.mar,
        status=analysis.status,
        details=str(image_path),
    )

    annotated = draw_overlay(
        frame,
        analysis,
        config,
        muted=alerts.muted,
        source_label=f"IMG: {image_path.name[:18]}",
    )

    saved_path = None
    if save_output:
        saved_path = save_annotated_frame(
            annotated, config.output_dir, prefix=f"img_{image_path.stem}"
        )
    return annotated, analysis, saved_path


def run_image_mode(
    target_path: Path,
    config: DetectorConfig,
    show_window: bool = True,
) -> List[FrameAnalysis]:
    """Analyze a single image or directory of images."""
    paths = collect_image_paths(target_path)
    if not paths:
        raise FileNotFoundError(f"No supported images found in {target_path}")

    alerts = AlertManager(
        enabled=config.audio_enabled,
        cooldown_seconds=config.alert_cooldown_seconds,
    )
    event_logger = EventLogger(config.log_dir)
    results: List[FrameAnalysis] = []

    with DrowsinessDetector(config) as detector:
        for idx, img_path in enumerate(paths, start=1):
            annotated, analysis, saved_path = analyze_image_file(
                img_path, detector, config, alerts, event_logger
            )
            results.append(analysis)
            print(
                f"[{idx}/{len(paths)}] {img_path.name}: status={analysis.status} "
                f"EAR={analysis.avg_ear:.3f} MAR={analysis.mar:.3f}"
                + (f" -> saved {saved_path}" if saved_path else "")
            )

            if show_window:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break

    if show_window:
        cv2.destroyAllWindows()
    return results


def _handle_video_alerts(
    analysis: FrameAnalysis,
    prev_drowsy: bool,
    prev_yawn: bool,
    alerts: AlertManager,
    event_logger: EventLogger,
    source_name: str,
) -> Tuple[bool, bool]:
    """Trigger sound while fatigued and log discrete onset events to CSV."""
    if analysis.is_drowsy:
        alerts.trigger("DROWSY")
        if not prev_drowsy:
            event_logger.log_event(
                source=source_name,
                event_type="DROWSY_DETECTED",
                ear=analysis.avg_ear,
                mar=analysis.mar,
                status=analysis.status,
                details=f"streak={analysis.drowsy_frames}",
            )
    if analysis.is_yawning:
        if not analysis.is_drowsy:
            alerts.trigger("YAWNING")
        if not prev_yawn:
            event_logger.log_event(
                source=source_name,
                event_type="YAWNING_DETECTED",
                ear=analysis.avg_ear,
                mar=analysis.mar,
                status=analysis.status,
                details=f"streak={analysis.yawn_frames}",
            )
    return analysis.is_drowsy, analysis.is_yawning


def run_stream_mode(
    source,
    config: DetectorConfig,
    source_label: str,
    mirror_webcam: bool = True,
) -> None:
    """Run real-time fatigue detection on a live webcam or video file."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video source ({source}). "
            "Check camera permissions on macOS (System Settings -> Privacy & Security -> Camera)."
        )

    alerts = AlertManager(
        enabled=config.audio_enabled,
        cooldown_seconds=config.alert_cooldown_seconds,
    )
    event_logger = EventLogger(config.log_dir)
    event_logger.logger.info("Started monitoring source=%s", source_label)

    prev_time = time.perf_counter()
    fps = 0.0
    prev_drowsy = False
    prev_yawn = False

    try:
        with DrowsinessDetector(config) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if mirror_webcam and isinstance(source, int):
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = now - prev_time
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                prev_time = now

                analysis = detector.process_frame(frame, single_image=False)
                prev_drowsy, prev_yawn = _handle_video_alerts(
                    analysis, prev_drowsy, prev_yawn, alerts, event_logger, source_label
                )

                annotated = draw_overlay(
                    frame,
                    analysis,
                    config,
                    fps=fps,
                    muted=alerts.muted,
                    source_label=source_label,
                )
                cv2.imshow(WINDOW_NAME, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    alerts.toggle_mute()
                elif key == ord("r"):
                    detector.reset_counters()
                elif key == ord("s"):
                    saved = save_annotated_frame(annotated, config.output_dir, prefix="snapshot")
                    event_logger.logger.info("Saved snapshot: %s", saved)
                elif key == ord("i"):
                    picked = _pick_image_via_dialog()
                    if picked is not None:
                        img_out, _, saved = analyze_image_file(
                            picked, detector, config, alerts, event_logger
                        )
                        print(f"Analyzed {picked.name} -> saved {saved}")
                        cv2.imshow(WINDOW_NAME, img_out)
                        cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        event_logger.logger.info("Stopped monitoring source=%s", source_label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness & Yawning Detection (OpenCV + MediaPipe Face Mesh)"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--image", type=Path, default=None, help="Path to an image or folder of images")
    parser.add_argument("--video", type=Path, default=None, help="Path to a video file")
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the Streamlit web application (streamlit_app.py)",
    )
    parser.add_argument("--ear-threshold", type=float, default=0.23, help="EAR threshold (default: 0.23)")
    parser.add_argument("--mar-threshold", type=float, default=0.55, help="MAR threshold (default: 0.55)")
    parser.add_argument("--ear-frames", type=int, default=18, help="Consecutive closed-eye frames (default: 18)")
    parser.add_argument("--mar-frames", type=int, default=12, help="Consecutive yawning frames (default: 12)")
    parser.add_argument("--mute", action="store_true", help="Start with audio alerts muted")
    parser.add_argument("--no-show", action="store_true", help="Process images without opening GUI window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.web:
        import subprocess
        import sys

        app_file = Path(__file__).resolve().parent / "streamlit_app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_file)], check=True)
        return

    config = DetectorConfig(
        ear_threshold=args.ear_threshold,
        mar_threshold=args.mar_threshold,
        ear_consec_frames=args.ear_frames,
        mar_consec_frames=args.mar_frames,
        audio_enabled=not args.mute,
    )

    if args.image is not None:
        run_image_mode(args.image, config, show_window=not args.no_show)
    elif args.video is not None:
        if not args.video.exists():
            raise FileNotFoundError(f"Video file not found: {args.video}")
        run_stream_mode(str(args.video), config, source_label=f"VID: {args.video.name[:16]}")
    else:
        run_stream_mode(args.camera, config, source_label=f"WEBCAM:{args.camera}")


if __name__ == "__main__":
    main()
