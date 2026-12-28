"""Shared data contracts between TV1, TV2, TV3, TV4, and TV5.

OWNED BY TV1 (Leader). Read-only for TV2, TV3, TV4, TV5.
Do NOT modify field names or types without Leader approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class CourtCalibration:
    """Result of court corner localization and Homography computation (TV2)."""

    corners_px: np.ndarray  # shape (4, 2), float32, clockwise: [TL, TR, BR, BL]
    homography_img_to_court: np.ndarray  # shape (3, 3), float64: image (u,v) -> court (X_m, Y_m)
    homography_court_to_img: np.ndarray  # shape (3, 3), float64: court (X_m, Y_m) -> image (u,v)
    near_court_roi_px: np.ndarray  # shape (N, 2), int32 polygon in image pixels for near-court half
    method: str = "auto"  # "auto" or "click"


@dataclass
class PlayerDetection:
    """Result of Stage 1 near-court player detection & tracking (TV3)."""

    bbox_xyxy: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in full-frame pixel coordinates
    confidence: float
    track_id: int = 1
    crop_bgr: Optional[np.ndarray] = None  # cropped player image for Stage 2


@dataclass
class FootPrediction:
    """Result of Stage 2 custom foot localization & jump classification (TV4)."""

    foot_uv_px: Tuple[float, float]  # (u, v) midpoint of feet in full-frame pixels
    foot_rel_in_crop: Tuple[float, float]  # (x_rel, y_rel) in [0, 1] inside bbox_xyxy
    is_jumping: bool
    jump_prob: float  # probability in [0, 1]
    confidence: float
    is_fallback: bool = False  # True only when trained weights are not loaded yet


@dataclass
class CourtPositionSample:
    """Filtered 2D court coordinate sample ready for realtime heatmap accumulation (TV5)."""

    timestamp_sec: float
    dt_sec: float
    raw_xy_m: Tuple[float, float]  # raw Homography projection (X_m, Y_m)
    filtered_xy_m: Tuple[float, float]  # jump-corrected & smoothed (X_m, Y_m)
    is_jumping: bool
    accepted_for_heatmap: bool = True
