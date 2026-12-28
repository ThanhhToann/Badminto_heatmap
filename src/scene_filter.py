"""Scene-cut & replay filter for fixed rear-court broadcast badminton videos (TV1 - Leader).

Detects whether the current video frame matches the calibrated main rear-court camera angle.
Rejects replays, close-up shots, black transitions, and breaks so they do not pollute
the 10-minute realtime heatmap.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class SceneFilter:
    """Validates whether an incoming frame is from the calibrated main court angle."""

    def __init__(self, config: Dict) -> None:
        sf_cfg = config.get("scene_filter", {})
        cc_cfg = config.get("court_color", {})
        self.min_green_ratio: float = float(sf_cfg.get("min_green_ratio", 0.35))
        self.min_hist_correlation: float = float(sf_cfg.get("min_hist_correlation", 0.55))
        self.hsv_lower = np.array(cc_cfg.get("hsv_green_lower", [32, 40, 40]), dtype=np.uint8)
        self.hsv_upper = np.array(cc_cfg.get("hsv_green_upper", [92, 255, 255]), dtype=np.uint8)

        self._court_mask: Optional[np.ndarray] = None
        self._ref_hist: Optional[np.ndarray] = None
        self._ref_green_ratio: float = 0.0
        self._frame_shape: Optional[Tuple[int, int]] = None

    def _build_default_mask(self, h: int, w: int) -> np.ndarray:
        """Fallback central-lower polygon approximating the court area in rear broadcast view."""
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array(
            [
                [int(w * 0.25), int(h * 0.40)],
                [int(w * 0.75), int(h * 0.40)],
                [int(w * 0.88), int(h * 0.94)],
                [int(w * 0.12), int(h * 0.94)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def _compute_features(self, frame_bgr: np.ndarray, mask: np.ndarray) -> Tuple[float, np.ndarray]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        green_in_roi = cv2.bitwise_and(green, mask)
        roi_pixels = max(int(np.count_nonzero(mask)), 1)
        green_ratio = float(np.count_nonzero(green_in_roi)) / float(roi_pixels)

        hist = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return green_ratio, hist

    def calibrate(
        self,
        frame_bgr: np.ndarray,
        court_corners_px: Optional[np.ndarray] = None,
    ) -> Tuple[float, Tuple[int, int]]:
        """Record reference court appearance from a verified main-angle frame."""
        h, w = frame_bgr.shape[:2]
        self._frame_shape = (h, w)
        if court_corners_px is not None and len(court_corners_px) >= 4:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.asarray(court_corners_px, dtype=np.int32)], 255)
            self._court_mask = mask
        else:
            self._court_mask = self._build_default_mask(h, w)

        self._ref_green_ratio, self._ref_hist = self._compute_features(frame_bgr, self._court_mask)
        return self._ref_green_ratio, (h, w)

    def check_frame(self, frame_bgr: np.ndarray) -> Tuple[bool, float, str]:
        """Return (is_main_angle, similarity_score, reason)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return False, 0.0, "empty_frame"

        h, w = frame_bgr.shape[:2]
        if self._court_mask is None or self._frame_shape != (h, w):
            mask = self._build_default_mask(h, w)
        else:
            mask = self._court_mask

        green_ratio, hist = self._compute_features(frame_bgr, mask)

        # Reject black/fade transitions quickly
        if float(np.mean(frame_bgr)) < 12.0:
            return False, 0.0, "black_or_fade_frame"

        hist_corr = 1.0
        if self._ref_hist is not None:
            hist_corr = float(cv2.compareHist(self._ref_hist, hist, cv2.HISTCMP_CORREL))

        # Dynamic floor relative to calibrated court green ratio if calibrated
        min_green = self.min_green_ratio
        if self._ref_green_ratio > 0.1:
            min_green = min(self.min_green_ratio, self._ref_green_ratio * 0.60)

        if green_ratio < min_green:
            return False, max(0.0, hist_corr), f"low_court_green({green_ratio:.2f}<{min_green:.2f})"

        if self._ref_hist is not None and hist_corr < self.min_hist_correlation:
            return False, max(0.0, hist_corr), f"low_hist_corr({hist_corr:.2f}<{self.min_hist_correlation:.2f})"

        score = 0.5 * min(1.0, green_ratio / max(min_green, 1e-6)) + 0.5 * max(0.0, hist_corr)
        return True, float(min(1.0, score)), "main_court_angle"
