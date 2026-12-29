"""Offline camera-delay/dropout and replay-verification A/B prototype."""

from .replay import CameraConfig, build_recording, evaluate_ab, simulate_camera, verify_replay

__all__ = ["CameraConfig", "build_recording", "evaluate_ab", "simulate_camera", "verify_replay"]
