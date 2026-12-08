"""Central configuration for thresholds, Face Mesh landmarks, and UI styling."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# MediaPipe Face Mesh landmark indices (468-point canonical topology)
# Ordered as [outer/inner corner, upper_1, upper_2, opposite corner, lower_2, lower_1]
LEFT_EYE_INDICES: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_INDICES: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# Inner lip landmarks:
# Horizontal corners: (78, 308)
# Vertical pairs: (82, 87), (13, 14), (312, 317)
MOUTH_CORNER_INDICES: Tuple[int, int] = (78, 308)
MOUTH_VERTICAL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (82, 87),
    (13, 14),
    (312, 317),
)
MOUTH_CONTOUR_INDICES: Tuple[int, ...] = (78, 82, 13, 312, 308, 317, 14, 87)

# BGR colors for OpenCV visualization
COLOR_GREEN: Tuple[int, int, int] = (60, 200, 90)
COLOR_YELLOW: Tuple[int, int, int] = (0, 215, 255)
COLOR_RED: Tuple[int, int, int] = (50, 50, 240)
COLOR_CYAN: Tuple[int, int, int] = (235, 200, 50)
COLOR_WHITE: Tuple[int, int, int] = (245, 245, 245)
COLOR_DARK_BG: Tuple[int, int, int] = (24, 24, 28)


@dataclass
class DetectorConfig:
    """Tunable parameters for drowsiness and yawning detection."""

    # Eye Aspect Ratio (EAR) threshold below which eyes are considered closed
    ear_threshold: float = 0.23
    # Consecutive closed-eye frames required in video mode before triggering DROWSY
    ear_consec_frames: int = 18

    # Mouth Aspect Ratio (MAR) threshold above which a yawn is detected
    mar_threshold: float = 0.55
    # Consecutive yawning frames required in video mode before triggering YAWNING
    mar_consec_frames: int = 12

    # MediaPipe Face Mesh settings
    refine_landmarks: bool = False
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Audio alert settings
    audio_enabled: bool = True
    alert_cooldown_seconds: float = 2.5

    # File paths
    log_dir: Path = Path("logs")
    output_dir: Path = Path("output")
