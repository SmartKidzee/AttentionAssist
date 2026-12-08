"""Modular Driver Drowsiness Detection package."""

from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector, FrameAnalysis

__all__ = ["DetectorConfig", "DrowsinessDetector", "FrameAnalysis"]
