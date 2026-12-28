"""Court Corner Detection & Calibration (TV2).

Supports:
  - Automatic detection (`detect_court_corners_auto`): HSV green-court segmentation +
    Canny/Hough line extraction + BWF perspective cross-ratio verification to locate
    the 4 outer doubles corners [TL, TR, BR, BL].
  - Interactive manual selection (`select_court_corners_click`): 4-point mouse click UI.
  - Unified entry point (`calibrate_court`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.homography import build_calibration_from_corners
from src.interfaces import CourtCalibration


def _order_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = pts[:, 0] - pts[:, 1]
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmax(diff))]
    bl = pts[int(np.argmin(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _line_x_at_y(seg: Tuple[float, float, float, float], y_ref: float) -> float:
    x1, y1, x2, y2 = seg
    if abs(y2 - y1) < 1e-6:
        return 0.5 * (x1 + x2)
    return x1 + (x2 - x1) * (y_ref - y1) / (y2 - y1)


def _fit_x_from_y(segments: List[Tuple[float, float, float, float, float]]) -> Tuple[float, float]:
    """Fit weighted line x = a * y + b from segments (x1, y1, x2, y2, length)."""
    ys: List[float] = []
    xs: List[float] = []
    ws: List[float] = []
    for x1, y1, x2, y2, length in segments:
        ys.extend([y1, y2])
        xs.extend([x1, x2])
        ws.extend([length, length])
    y_arr = np.asarray(ys, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    w_arr = np.asarray(ws, dtype=np.float64)
    w_sum = np.sum(w_arr)
    y_mean = np.sum(w_arr * y_arr) / w_sum
    x_mean = np.sum(w_arr * x_arr) / w_sum
    dy = y_arr - y_mean
    denom = np.sum(w_arr * dy * dy)
    if denom < 1e-9:
        return 0.0, float(x_mean)
    a = float(np.sum(w_arr * dy * (x_arr - x_mean)) / denom)
    b = float(x_mean - a * y_mean)
    return a, b


def _cluster_1d(
    items: List[Tuple[float, float, Tuple[float, float, float, float, float]]],
    tol: float,
) -> List[Tuple[float, float, List[Tuple[float, float, float, float, float]]]]:
    """Cluster items (coord, weight, payload) by coordinate proximity.

    Returns list of (weighted_mean_coord, total_weight, payloads).
    """
    if not items:
        return []
    sorted_items = sorted(items, key=lambda t: t[0])
    clusters: List[List[Tuple[float, float, Tuple[float, float, float, float, float]]]] = [[sorted_items[0]]]
    for item in sorted_items[1:]:
        cur = clusters[-1]
        cur_mean = sum(x[0] * x[1] for x in cur) / max(sum(x[1] for x in cur), 1e-6)
        if abs(item[0] - cur_mean) <= tol:
            cur.append(item)
        else:
            clusters.append([item])

    out = []
    for cl in clusters:
        tot_w = sum(x[1] for x in cl)
        mean_c = sum(x[0] * x[1] for x in cl) / max(tot_w, 1e-6)
        out.append((mean_c, tot_w, [x[2] for x in cl]))
    return out


def _score_bwf_model(
    corners: np.ndarray,
    white_dilated: np.ndarray,
    config: Dict,
) -> float:
    """Score candidate [TL, TR, BR, BL] against expected BWF court white lines."""
    h_img, w_img = white_dilated.shape[:2]
    court_cfg = config.get("court", {})
    cw = float(court_cfg.get("width_m", 6.10))
    cl = float(court_cfg.get("length_m", 13.40))
    sm = float(court_cfg.get("singles_margin_m", 0.46))
    net_y = float(court_cfg.get("net_y_m", 6.70))
    short_off = float(court_cfg.get("short_service_offset_m", 1.98))
    long_off = float(court_cfg.get("long_service_doubles_offset_m", 0.76))

    src_m = np.array([[0.0, 0.0], [cw, 0.0], [cw, cl], [0.0, cl]], dtype=np.float32)
    H_inv = cv2.getPerspectiveTransform(src_m, corners.astype(np.float32))

    # Sample key horizontal lines (including outer back boundaries and interior lines)
    horiz_ys = [0.0, long_off, net_y - short_off, net_y + short_off, cl - long_off, cl]
    horiz_weights = [1.4, 1.0, 1.1, 1.1, 1.0, 1.4]
    xs = np.linspace(0.15, cw - 0.15, 36, dtype=np.float32)

    score = 0.0
    weight_sum = 0.0
    for y_m, w_line in zip(horiz_ys, horiz_weights):
        pts_m = np.stack([xs, np.full_like(xs, y_m)], axis=1).reshape(-1, 1, 2)
        pts_px = cv2.perspectiveTransform(pts_m, H_inv).reshape(-1, 2)
        us = np.rint(pts_px[:, 0]).astype(np.int32)
        vs = np.rint(pts_px[:, 1]).astype(np.int32)
        valid = (us >= 0) & (us < w_img) & (vs >= 0) & (vs < h_img)
        if np.any(valid):
            hits = white_dilated[vs[valid], us[valid]] > 0
            ratio = float(np.sum(hits)) / float(len(xs))
        else:
            ratio = 0.0
        score += w_line * ratio
        weight_sum += w_line

    # Sample vertical lines (outer sidelines, singles sidelines, center lines)
    vert_specs = [
        (0.0, 0.2, cl - 0.2, 1.2),
        (cw, 0.2, cl - 0.2, 1.2),
        (sm, 0.2, cl - 0.2, 0.8),
        (cw - sm, 0.2, cl - 0.2, 0.8),
        (cw * 0.5, 0.2, net_y - short_off, 0.7),
        (cw * 0.5, net_y + short_off, cl - 0.2, 0.7),
    ]
    for x_m, y0_m, y1_m, w_line in vert_specs:
        ys_m = np.linspace(y0_m, y1_m, 28, dtype=np.float32)
        pts_m = np.stack([np.full_like(ys_m, x_m), ys_m], axis=1).reshape(-1, 1, 2)
        pts_px = cv2.perspectiveTransform(pts_m, H_inv).reshape(-1, 2)
        us = np.rint(pts_px[:, 0]).astype(np.int32)
        vs = np.rint(pts_px[:, 1]).astype(np.int32)
        valid = (us >= 0) & (us < w_img) & (vs >= 0) & (vs < h_img)
        if np.any(valid):
            hits = white_dilated[vs[valid], us[valid]] > 0
            ratio = float(np.sum(hits)) / float(len(ys_m))
        else:
            ratio = 0.0
        score += w_line * ratio
        weight_sum += w_line

    return score / max(weight_sum, 1e-6)


def _fallback_corners_from_contour(contour: np.ndarray) -> np.ndarray:
    """Fallback corner extraction from largest green court contour."""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
    if len(approx) == 4:
        return _order_corners_clockwise(approx.reshape(4, 2))
    pts = contour.reshape(-1, 2).astype(np.float32)
    return _order_corners_clockwise(
        np.array(
            [
                pts[np.argmin(pts[:, 0] + pts[:, 1])],
                pts[np.argmax(pts[:, 0] - pts[:, 1])],
                pts[np.argmax(pts[:, 0] + pts[:, 1])],
                pts[np.argmin(pts[:, 0] - pts[:, 1])],
            ],
            dtype=np.float32,
        )
    )


def detect_court_corners_auto(frame_bgr: np.ndarray, config: Dict) -> np.ndarray:
    """Detect 4 outer BWF court corners [TL, TR, BR, BL] automatically via HSV + Canny/Hough."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    h, w = frame_bgr.shape[:2]
    cc_cfg = (config or {}).get("court_color", {})
    hsv_lower = np.array(cc_cfg.get("hsv_green_lower", [32, 40, 40]), dtype=np.uint8)
    hsv_upper = np.array(cc_cfg.get("hsv_green_upper", [92, 255, 255]), dtype=np.uint8)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    green_closed = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(green_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No green court region detected in frame.")

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.05 * h * w:
        raise RuntimeError("Detected green region is too small to be a court.")

    gx, gy, gw, gh = cv2.boundingRect(largest)
    court_roi = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(court_roi, [largest], -1, 255, -1)
    erode_k = max(5, int(round(min(h, w) * 0.01)))
    court_roi_eroded = cv2.erode(court_roi, np.ones((erode_k, erode_k), dtype=np.uint8))

    # Extract white court tape inside green mat
    white_mask = cv2.inRange(hsv, np.array([0, 0, 165], dtype=np.uint8), np.array([179, 90, 255], dtype=np.uint8))
    white_court = cv2.bitwise_and(white_mask, court_roi_eroded)
    white_dilated = cv2.dilate(white_court, np.ones((5, 5), dtype=np.uint8))

    edges = cv2.Canny(white_court, 50, 150)
    min_len = max(30, int(round(min(h, w) * 0.06)))
    raw_lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=45, minLineLength=min_len, maxLineGap=25)
    if raw_lines is None or len(raw_lines) == 0:
        return _fallback_corners_from_contour(largest)

    lines = raw_lines.reshape(-1, 4)
    y_mid = gy + 0.55 * gh
    cx = gx + 0.50 * gw

    left_items: List[Tuple[float, float, Tuple[float, float, float, float, float]]] = []
    right_items: List[Tuple[float, float, Tuple[float, float, float, float, float]]] = []
    horiz_segs: List[Tuple[float, float, float, float, float]] = []

    for seg in lines:
        x1, y1, x2, y2 = map(float, seg)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < 1e-3:
            continue
        ang = abs(float(np.degrees(np.arctan2(dy, dx))))
        if ang > 90.0:
            ang = 180.0 - ang

        if ang < 10.0:
            horiz_segs.append((x1, y1, x2, y2, length))
        elif 40.0 < ang < 86.0:
            xm = _line_x_at_y((x1, y1, x2, y2), y_mid)
            payload = (x1, y1, x2, y2, length)
            # Slope sign in rear perspective: left sideline goes right as y decreases -> dx/dy < 0
            slope_dx_dy = dx / dy if abs(dy) > 1e-6 else 0.0
            if xm < cx - 0.12 * gw and slope_dx_dy < -0.05:
                left_items.append((xm, length, payload))
            elif xm > cx + 0.12 * gw and slope_dx_dy > 0.05:
                right_items.append((xm, length, payload))

    left_clusters = _cluster_1d(left_items, tol=max(12.0, 0.025 * gw))
    right_clusters = _cluster_1d(right_items, tol=max(12.0, 0.025 * gw))

    min_side_support = max(60.0, 0.22 * gh)
    valid_left = [c for c in left_clusters if c[1] >= min_side_support] or left_clusters
    valid_right = [c for c in right_clusters if c[1] >= min_side_support] or right_clusters

    if not valid_left or not valid_right or not horiz_segs:
        return _fallback_corners_from_contour(largest)

    # Outer doubles sidelines are the leftmost on left and rightmost on right
    left_outer = min(valid_left, key=lambda c: c[0])
    right_outer = max(valid_right, key=lambda c: c[0])

    la, lb = _fit_x_from_y(left_outer[2])
    ra, rb = _fit_x_from_y(right_outer[2])

    # Filter horizontal segments inside the outer sidelines and cluster by y
    horiz_items: List[Tuple[float, float, Tuple[float, float, float, float, float]]] = []
    for x1, y1, x2, y2, length in horiz_segs:
        ym = 0.5 * (y1 + y2)
        xm = 0.5 * (x1 + x2)
        xl = la * ym + lb
        xr = ra * ym + rb
        if xl - 20.0 <= xm <= xr + 20.0:
            horiz_items.append((ym, length, (x1, y1, x2, y2, length)))

    y_clusters = _cluster_1d(horiz_items, tol=max(4.0, 0.015 * gh))
    min_h_support = max(45.0, 0.08 * gw)
    strong_y = [c for c in y_clusters if c[1] >= min_h_support] or y_clusters

    top_cands = sorted([c[0] for c in strong_y if c[0] < gy + 0.45 * gh])
    bot_cands = sorted([c[0] for c in strong_y if c[0] > gy + 0.65 * gh])

    if not top_cands or not bot_cands:
        return _fallback_corners_from_contour(largest)

    best_score = -1.0
    best_corners: Optional[np.ndarray] = None

    for y_top in top_cands[:6]:
        for y_bot in bot_cands[-6:]:
            if y_bot - y_top < 0.35 * gh:
                continue
            tl = [la * y_top + lb, y_top]
            tr = [ra * y_top + rb, y_top]
            br = [ra * y_bot + rb, y_bot]
            bl = [la * y_bot + lb, y_bot]
            cand = np.array([tl, tr, br, bl], dtype=np.float32)

            # Sanity check: valid trapezoid width ordering
            if tr[0] - tl[0] < 40 or br[0] - bl[0] < 60:
                continue

            score = _score_bwf_model(cand, white_dilated, config)
            if score > best_score:
                best_score = score
                best_corners = cand

    if best_corners is None:
        return _fallback_corners_from_contour(largest)

    return _order_corners_clockwise(best_corners)


def select_court_corners_click(frame_bgr: np.ndarray) -> np.ndarray:
    """Interactive OpenCV mouse click UI to select 4 outer court corners [TL, TR, BR, BL]."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    labels = ["1.TL (far-left)", "2.TR (far-right)", "3.BR (near-right)", "4.BL (near-left)"]
    points: List[Tuple[float, float]] = []
    win_name = "Select 4 Court Corners [TL -> TR -> BR -> BL]"

    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            vis = frame_bgr.copy()
            for idx, (px, py) in enumerate(points):
                pt_i = (int(round(px)), int(round(py)))
                cv2.circle(vis, pt_i, 6, (0, 255, 255), -1)
                cv2.putText(
                    vis,
                    labels[idx],
                    (pt_i[0] + 8, max(20, pt_i[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            if len(points) >= 2:
                pts_arr = np.array(points, dtype=np.int32)
                cv2.polylines(vis, [pts_arr], len(points) == 4, (0, 255, 0), 2)

            if len(points) < 4:
                prompt = f"Click {labels[len(points)]} | R=Reset, Z=Undo, ESC=Cancel"
            else:
                prompt = "4 points selected! Press ENTER/SPACE to confirm, R=Reset, Z=Undo"

            cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 760), 40), (0, 0, 0), -1)
            cv2.putText(vis, prompt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("r"), ord("c")):
                points.clear()
            elif key in (ord("z"), 8) and points:
                points.pop()
            elif key in (13, 32, ord("y")) and len(points) == 4:
                break
            elif key == 27:
                raise RuntimeError("Manual court corner selection cancelled by user.")
    finally:
        cv2.destroyWindow(win_name)

    return _order_corners_clockwise(np.array(points, dtype=np.float32))


def calibrate_court(
    frame_bgr: np.ndarray,
    config: Dict,
    mode: str = "auto",
    manual_corners: Optional[np.ndarray] = None,
) -> CourtCalibration:
    """Calibrate court Homography and near-court ROI using 'auto' or 'click' mode."""
    if manual_corners is not None:
        corners = _order_corners_clockwise(np.asarray(manual_corners, dtype=np.float32))
        used_method = "click" if mode == "click" else mode
        return build_calibration_from_corners(corners, config, method=used_method)

    if mode == "auto":
        corners = detect_court_corners_auto(frame_bgr, config)
        return build_calibration_from_corners(corners, config, method="auto")
    if mode == "click":
        corners = select_court_corners_click(frame_bgr)
        return build_calibration_from_corners(corners, config, method="click")

    raise ValueError(f"Unsupported court calibration mode: {mode!r}. Expected 'auto' or 'click'.")
