"""Court Homography & 2D BWF Court Rendering (TV2).

Coordinate convention (BWF doubles outer court):
  - TL (0): (0.00,  0.00) m  — far-left corner
  - TR (1): (6.10,  0.00) m  — far-right corner
  - BR (2): (6.10, 13.40) m  — near-right corner
  - BL (3): (0.00, 13.40) m  — near-left corner
  - Net line: Y = 6.70 m
  - Near-court half: X in [0.00, 6.10] m, Y in [6.70, 13.40] m
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.interfaces import CourtCalibration


def _court_dims(config: Optional[Dict]) -> Dict[str, float]:
    court = (config or {}).get("court", {})
    return {
        "width_m": float(court.get("width_m", 6.10)),
        "length_m": float(court.get("length_m", 13.40)),
        "singles_margin_m": float(court.get("singles_margin_m", 0.46)),
        "net_y_m": float(court.get("net_y_m", 6.70)),
        "short_service_offset_m": float(court.get("short_service_offset_m", 1.98)),
        "long_service_doubles_offset_m": float(court.get("long_service_doubles_offset_m", 0.76)),
    }


def build_calibration_from_corners(
    corners_px: np.ndarray,
    config: Dict,
    method: str = "auto",
) -> CourtCalibration:
    """Build CourtCalibration from 4 clockwise outer court corners [TL, TR, BR, BL]."""
    corners = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    dims = _court_dims(config)
    cw = dims["width_m"]
    cl = dims["length_m"]

    dst_court = np.array(
        [
            [0.0, 0.0],
            [cw, 0.0],
            [cw, cl],
            [0.0, cl],
        ],
        dtype=np.float32,
    )

    H_img_to_court = cv2.getPerspectiveTransform(corners, dst_court).astype(np.float64)
    H_court_to_img = cv2.getPerspectiveTransform(dst_court, corners).astype(np.float64)

    roi_cfg = (config or {}).get("near_court_roi", {})
    x_min = float(roi_cfg.get("x_min_m", -0.80))
    x_max = float(roi_cfg.get("x_max_m", cw + 0.80))
    y_min = float(roi_cfg.get("y_min_m", dims["net_y_m"] - 0.20))
    y_max = float(roi_cfg.get("y_max_m", cl + 1.10))

    roi_court = np.array(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    roi_px = cv2.perspectiveTransform(roi_court, H_court_to_img).reshape(-1, 2)
    roi_px = np.rint(roi_px).astype(np.int32)

    return CourtCalibration(
        corners_px=corners,
        homography_img_to_court=H_img_to_court,
        homography_court_to_img=H_court_to_img,
        near_court_roi_px=roi_px,
        method=method,
    )


def project_point_to_court(
    uv_px: Tuple[float, float],
    H: np.ndarray,
) -> Tuple[float, float]:
    """Project an image pixel (u, v) into 2D court coordinates (X_m, Y_m)."""
    pt = np.array([[[float(uv_px[0]), float(uv_px[1])]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, np.asarray(H, dtype=np.float64))[0, 0]
    return float(out[0]), float(out[1])


def project_court_to_image(
    xy_m: Tuple[float, float],
    H_inv: np.ndarray,
) -> Tuple[float, float]:
    """Project a 2D court coordinate (X_m, Y_m) back to image pixels (u, v)."""
    pt = np.array([[[float(xy_m[0]), float(xy_m[1])]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, np.asarray(H_inv, dtype=np.float64))[0, 0]
    return float(out[0]), float(out[1])


def draw_court_2d(
    scale_px_per_m: int = 50,
    config: Optional[Dict] = None,
) -> np.ndarray:
    """Draw a standard 2D BWF badminton court (6.1m x 13.4m), highlighting the near half."""
    dims = _court_dims(config)
    scale = int(scale_px_per_m)
    cw = dims["width_m"]
    cl = dims["length_m"]
    sm = dims["singles_margin_m"]
    net_y = dims["net_y_m"]
    short_off = dims["short_service_offset_m"]
    long_off = dims["long_service_doubles_offset_m"]

    w_px = int(round(cw * scale))
    h_px = int(round(cl * scale))
    net_y_px = int(round(net_y * scale))

    def _px(x_m: float, y_m: float) -> Tuple[int, int]:
        x = int(np.clip(round(x_m * scale), 1, w_px - 2))
        y = int(np.clip(round(y_m * scale), 1, h_px - 2))
        return x, y

    canvas = np.zeros((h_px, w_px, 3), dtype=np.uint8)
    # Far half (dimmer green) vs Near half (brighter BWF green, Y in [6.7, 13.4])
    canvas[:net_y_px, :] = (38, 86, 44)
    canvas[net_y_px:, :] = (54, 128, 64)

    # Subtle highlight border around near-court half
    cv2.rectangle(canvas, (1, net_y_px), (w_px - 2, h_px - 2), (80, 175, 95), 3)

    line_color = (245, 245, 245)
    t_line = max(1, scale // 25)

    # Outer doubles boundary
    cv2.rectangle(canvas, (1, 1), (w_px - 2, h_px - 2), line_color, t_line)

    # Singles sidelines
    for x_m in (sm, cw - sm):
        cv2.line(canvas, _px(x_m, 0.0), _px(x_m, cl), line_color, t_line)

    # Doubles long service lines
    for y_m in (long_off, cl - long_off):
        cv2.line(canvas, _px(0.0, y_m), _px(cw, y_m), line_color, t_line)

    # Short service lines
    far_short_y = net_y - short_off
    near_short_y = net_y + short_off
    for y_m in (far_short_y, near_short_y):
        cv2.line(canvas, _px(0.0, y_m), _px(cw, y_m), line_color, t_line)

    # Center lines (from short service line to back boundary in each half)
    cx_m = cw * 0.5
    cv2.line(canvas, _px(cx_m, 0.0), _px(cx_m, far_short_y), line_color, t_line)
    cv2.line(canvas, _px(cx_m, near_short_y), _px(cx_m, cl), line_color, t_line)

    # Net line (Y = 6.70 m) drawn prominently in warm gold/white
    cv2.line(canvas, (0, net_y_px), (w_px - 1, net_y_px), (0, 220, 255), max(2, t_line + 1))

    # Subtle labels in far/near halves
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, scale / 115.0)
    cv2.putText(canvas, "FAR COURT", (10, max(20, net_y_px - 12)), font, font_scale, (195, 225, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, "NEAR COURT (TARGET)", (10, min(h_px - 12, net_y_px + 22)), font, font_scale, (220, 255, 225), 1, cv2.LINE_AA)

    return canvas
