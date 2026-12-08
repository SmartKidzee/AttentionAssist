"""Geometric fatigue metrics: Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR)."""

from typing import Iterable, List, Sequence, Tuple
import math

from drowsiness_detector.config import MOUTH_CORNER_INDICES, MOUTH_VERTICAL_PAIRS

Point2D = Tuple[float, float]


def euclidean_distance(p1: Point2D, p2: Point2D) -> float:
    """Return Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def extract_landmark_points(
    face_landmarks: Sequence,
    indices: Iterable[int],
    frame_width: int,
    frame_height: int,
) -> List[Point2D]:
    """Convert normalized MediaPipe landmarks into pixel (x, y) coordinates."""
    return [
        (
            face_landmarks[idx].x * frame_width,
            face_landmarks[idx].y * frame_height,
        )
        for idx in indices
    ]


def calculate_ear(eye_points: Sequence[Point2D]) -> float:
    """
    Calculate the Eye Aspect Ratio (EAR) from 6 ordered eye landmarks:
    [p1(corner), p2(upper_1), p3(upper_2), p4(corner), p5(lower_2), p6(lower_1)].
    """
    if len(eye_points) != 6:
        raise ValueError(f"Expected 6 eye points for EAR, got {len(eye_points)}")

    vertical_1 = euclidean_distance(eye_points[1], eye_points[5])
    vertical_2 = euclidean_distance(eye_points[2], eye_points[4])
    horizontal = euclidean_distance(eye_points[0], eye_points[3])

    if horizontal <= 1e-6:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_mar(
    face_landmarks: Sequence,
    frame_width: int,
    frame_height: int,
) -> float:
    """
    Calculate Mouth Aspect Ratio (MAR) using inner lip landmarks.

    MAR = mean(vertical inner lip openings) / horizontal inner mouth width.
    """
    left_corner, right_corner = extract_landmark_points(
        face_landmarks, MOUTH_CORNER_INDICES, frame_width, frame_height
    )
    horizontal = euclidean_distance(left_corner, right_corner)
    if horizontal <= 1e-6:
        return 0.0

    vertical_sum = 0.0
    for upper_idx, lower_idx in MOUTH_VERTICAL_PAIRS:
        upper_pt, lower_pt = extract_landmark_points(
            face_landmarks, (upper_idx, lower_idx), frame_width, frame_height
        )
        vertical_sum += euclidean_distance(upper_pt, lower_pt)

    return vertical_sum / (len(MOUTH_VERTICAL_PAIRS) * horizontal)
