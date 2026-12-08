"""MediaPipe Face Mesh drowsiness and yawning detector."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

from drowsiness_detector.config import (
    LEFT_EYE_INDICES,
    MOUTH_CONTOUR_INDICES,
    RIGHT_EYE_INDICES,
    DetectorConfig,
)
from drowsiness_detector.metrics import (
    Point2D,
    calculate_ear,
    calculate_mar,
    extract_landmark_points,
)


@dataclass
class FrameAnalysis:
    """Result of analyzing a single video frame or still image."""

    face_detected: bool = False
    left_ear: float = 0.0
    right_ear: float = 0.0
    avg_ear: float = 0.0
    mar: float = 0.0
    is_drowsy: bool = False
    is_yawning: bool = False
    drowsy_frames: int = 0
    yawn_frames: int = 0
    total_drowsy_events: int = 0
    total_yawn_events: int = 0
    status: str = "NO FACE"
    left_eye_points: List[Point2D] = field(default_factory=list)
    right_eye_points: List[Point2D] = field(default_factory=list)
    mouth_points: List[Point2D] = field(default_factory=list)


class DrowsinessDetector:
    """Real-time and single-image driver fatigue detector using MediaPipe Face Mesh."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self._mp_face_mesh = mp.solutions.face_mesh

        self._video_mesh = self._create_face_mesh(static_image_mode=False)
        self._image_mesh: Optional[object] = None

        self.drowsy_frames = 0
        self.yawn_frames = 0
        self.total_drowsy_events = 0
        self.total_yawn_events = 0
        self._drowsy_active = False
        self._yawn_active = False

    def _create_face_mesh(self, static_image_mode: bool):
        return self._mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=self.config.refine_landmarks,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def warmup(self) -> None:
        """Pre-compile MediaPipe TFLite graph so the first live camera frame does not stall."""
        if self._video_mesh is not None:
            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
            self._video_mesh.process(dummy)

    def reset_counters(self) -> None:
        """Reset frame streaks and cumulative event counters."""
        self.drowsy_frames = 0
        self.yawn_frames = 0
        self.total_drowsy_events = 0
        self.total_yawn_events = 0
        self._drowsy_active = False
        self._yawn_active = False

    def process_frame(
        self, frame_bgr: np.ndarray, single_image: bool = False
    ) -> FrameAnalysis:
        """
        Analyze a BGR OpenCV frame for eye closure and yawning.

        When `single_image=True`, uses MediaPipe static image mode and flags
        drowsiness/yawning immediately from threshold crossings (no frame streak needed).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameAnalysis()

        height, width = frame_bgr.shape[:2]
        if not single_image and width > 640:
            scale = 640.0 / float(width)
            infer_bgr = cv2.resize(frame_bgr, (640, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        else:
            infer_bgr = frame_bgr

        rgb_frame = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        if single_image:
            if self._image_mesh is None:
                self._image_mesh = self._create_face_mesh(static_image_mode=True)
            results = self._image_mesh.process(rgb_frame)
        else:
            results = self._video_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            if not single_image:
                self.drowsy_frames = 0
                self.yawn_frames = 0
                self._drowsy_active = False
                self._yawn_active = False
            return FrameAnalysis(
                face_detected=False,
                total_drowsy_events=self.total_drowsy_events,
                total_yawn_events=self.total_yawn_events,
                status="NO FACE",
            )

        face_landmarks = results.multi_face_landmarks[0].landmark
        left_eye = extract_landmark_points(face_landmarks, LEFT_EYE_INDICES, width, height)
        right_eye = extract_landmark_points(face_landmarks, RIGHT_EYE_INDICES, width, height)
        mouth = extract_landmark_points(face_landmarks, MOUTH_CONTOUR_INDICES, width, height)

        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0
        mar = calculate_mar(face_landmarks, width, height)

        is_drowsy, is_yawning = self._evaluate_fatigue_state(
            avg_ear=avg_ear, mar=mar, single_image=single_image
        )
        status = self._format_status(is_drowsy, is_yawning)

        return FrameAnalysis(
            face_detected=True,
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            mar=mar,
            is_drowsy=is_drowsy,
            is_yawning=is_yawning,
            drowsy_frames=self.drowsy_frames,
            yawn_frames=self.yawn_frames,
            total_drowsy_events=self.total_drowsy_events,
            total_yawn_events=self.total_yawn_events,
            status=status,
            left_eye_points=left_eye,
            right_eye_points=right_eye,
            mouth_points=mouth,
        )

    def _evaluate_fatigue_state(
        self, avg_ear: float, mar: float, single_image: bool
    ) -> Tuple[bool, bool]:
        """Update temporal counters (or evaluate immediately for single images)."""
        eye_closed = avg_ear < self.config.ear_threshold
        mouth_open = mar > self.config.mar_threshold

        if single_image:
            return eye_closed, mouth_open

        # Temporal hysteresis for live video so normal blinks are ignored
        if eye_closed:
            self.drowsy_frames += 1
        else:
            self.drowsy_frames = 0
            self._drowsy_active = False

        is_drowsy = self.drowsy_frames >= self.config.ear_consec_frames
        if is_drowsy and not self._drowsy_active:
            self._drowsy_active = True
            self.total_drowsy_events += 1

        if mouth_open:
            self.yawn_frames += 1
        else:
            self.yawn_frames = 0
            self._yawn_active = False

        is_yawning = self.yawn_frames >= self.config.mar_consec_frames
        if is_yawning and not self._yawn_active:
            self._yawn_active = True
            self.total_yawn_events += 1

        return is_drowsy, is_yawning

    @staticmethod
    def _format_status(is_drowsy: bool, is_yawning: bool) -> str:
        if is_drowsy and is_yawning:
            return "DROWSY + YAWNING"
        if is_drowsy:
            return "DROWSY"
        if is_yawning:
            return "YAWNING"
        return "ALERT"

    def close(self) -> None:
        """Release MediaPipe Face Mesh resources."""
        if self._video_mesh is not None:
            self._video_mesh.close()
            self._video_mesh = None
        if self._image_mesh is not None:
            self._image_mesh.close()
            self._image_mesh = None

    def __enter__(self) -> "DrowsinessDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
