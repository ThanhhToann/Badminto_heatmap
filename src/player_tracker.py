"""Stage 1: Near-court single player detection & tracking (TV3).

Detects and tracks ONLY the single badminton player operating inside the
near-court ROI (`calibration.near_court_roi_px`), ignoring the far-court
opponent, umpire, service/line judges, and spectators.

Supports two backends:
  - ``opencv_hybrid``: Pure OpenCV + NumPy (no torch/ultralytics required),
    combining inverse-green HSV court segmentation, morphology, MOG2 motion
    fusion, geometry/court-space filtering, IoU association, and EMA smoothing.
  - ``yolo``: Optional standard object detector (``person`` class bbox only;
    pose models are strictly forbidden).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.interfaces import CourtCalibration, PlayerDetection


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _project_point_to_court(uv_px: Tuple[float, float], H: np.ndarray) -> Tuple[float, float]:
    """Project an image pixel (u, v) to 2D court coordinates (X_m, Y_m)."""
    pt = np.array([[[float(uv_px[0]), float(uv_px[1])]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)[0, 0]
    return float(out[0]), float(out[1])


class NearCourtPlayerTracker:
    """Single near-court badminton player detector and tracker (Stage 1)."""

    def __init__(self, config: Dict, backend: str = "auto") -> None:
        self.config = config
        pt_cfg = config.get("player_tracker", {})
        cc_cfg = config.get("court_color", {})
        court_cfg = config.get("court", {})
        roi_cfg = config.get("near_court_roi", {})

        self.min_area_ratio: float = float(pt_cfg.get("min_area_ratio", 0.0025))
        self.max_area_ratio: float = float(pt_cfg.get("max_area_ratio", 0.18))
        self.min_aspect: float = float(pt_cfg.get("min_aspect_h_over_w", 0.9))
        self.max_aspect: float = float(pt_cfg.get("max_aspect_h_over_w", 4.0))
        self.crop_pad_ratio: float = float(pt_cfg.get("crop_pad_ratio", 0.12))
        self.ema_alpha: float = float(pt_cfg.get("ema_alpha", 0.6))
        self.min_iou_match: float = float(pt_cfg.get("min_iou_match", 0.15))
        self.max_lost_frames: int = int(pt_cfg.get("max_lost_frames", 5))
        self.yolo_model_path: str = str(pt_cfg.get("yolo_model", "yolov8n.pt"))
        self.yolo_conf: float = float(pt_cfg.get("yolo_conf", 0.25))

        self.hsv_lower = np.array(cc_cfg.get("hsv_green_lower", [32, 40, 40]), dtype=np.uint8)
        self.hsv_upper = np.array(cc_cfg.get("hsv_green_upper", [92, 255, 255]), dtype=np.uint8)

        self.net_y_m: float = float(court_cfg.get("net_y_m", 6.70))
        self.roi_x_min_m: float = float(roi_cfg.get("x_min_m", -0.80))
        self.roi_x_max_m: float = float(roi_cfg.get("x_max_m", 6.90))
        self.roi_y_min_m: float = float(roi_cfg.get("y_min_m", 6.50))
        self.roi_y_max_m: float = float(roi_cfg.get("y_max_m", 14.50))

        self._yolo_model = None
        self.backend_name: str = self._resolve_backend(backend)

        self._bg_subtractor = self._create_mog2()
        self._frame_count: int = 0
        self._ema_bbox: Optional[np.ndarray] = None
        self._last_bbox: Optional[Tuple[int, int, int, int]] = None
        self._lost_frames: int = 0

    def _create_mog2(self) -> cv2.BackgroundSubtractorMOG2:
        return cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=36, detectShadows=False
        )

    def _resolve_backend(self, backend: str) -> str:
        req = str(backend).strip().lower()
        if req not in ("auto", "opencv_hybrid", "yolo"):
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'auto', 'opencv_hybrid', or 'yolo'.")

        if req == "opencv_hybrid":
            return "opencv_hybrid"

        if "pose" in self.yolo_model_path.lower():
            raise ValueError("Pose models are forbidden by project rules; use a bbox-only person detector.")

        try:
            from ultralytics import YOLO  # type: ignore

            self._yolo_model = YOLO(self.yolo_model_path)
            return "yolo"
        except Exception as exc:
            if req == "yolo":
                raise ImportError(
                    f"Failed to initialize YOLO backend ('{self.yolo_model_path}'): {exc}"
                ) from exc
            return "opencv_hybrid"

    def reset(self) -> None:
        """Reset temporal background model and tracking state."""
        self._bg_subtractor = self._create_mog2()
        self._frame_count = 0
        self._ema_bbox = None
        self._last_bbox = None
        self._lost_frames = 0

    @staticmethod
    def _odd_kernel(size: float, minimum: int = 3) -> int:
        val = max(minimum, int(round(size)))
        return val if val % 2 == 1 else val + 1

    def _build_roi_masks(
        self, frame_shape: Tuple[int, int], roi_poly: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact near-court ROI mask and upward-expanded search mask (for player head/torso)."""
        h, w = frame_shape
        roi_i32 = np.asarray(roi_poly, dtype=np.int32).reshape(-1, 2)

        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [roi_i32], 255)

        exp_pts = roi_i32.copy()
        min_y = int(exp_pts[:, 1].min())
        max_y = int(exp_pts[:, 1].max())
        top_band = min_y + int(0.25 * max(1, max_y - min_y))
        headroom = int(round(0.18 * h))
        top_indices = exp_pts[:, 1] <= top_band
        exp_pts[top_indices, 1] = np.maximum(0, exp_pts[top_indices, 1] - headroom)

        expanded_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(expanded_mask, [exp_pts], 255)
        return roi_mask, expanded_mask

    def _build_court_mat_mask(self, green_mask: np.ndarray, fallback_mask: np.ndarray) -> np.ndarray:
        """Extract the filled green court mat hull to exclude off-court red/surround regions."""
        h, w = green_mask.shape[:2]
        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return fallback_mask

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 0.05 * float(h * w):
            return fallback_mask

        hull = cv2.convexHull(largest)
        mat_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mat_mask, [hull], -1, 255, thickness=-1)
        erode_k = self._odd_kernel(min(h, w) * 0.008, minimum=3)
        return cv2.erode(mat_mask, np.ones((erode_k, erode_k), dtype=np.uint8))

    def _is_valid_near_court_candidate(
        self,
        box: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
        calibration: CourtCalibration,
        solidity: float = 1.0,
    ) -> bool:
        """Check area ratio, aspect ratio, solidity, ROI polygon, and court-space Y_m bounds."""
        h_img, w_img = frame_shape
        x1, y1, x2, y2 = box
        bw = max(0, x2 - x1)
        bh = max(0, y2 - y1)
        if bw <= 0 or bh <= 0:
            return False

        area_ratio = (bw * bh) / float(max(1, h_img * w_img))
        if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
            return False

        aspect = bh / float(bw)
        if not (self.min_aspect <= aspect <= self.max_aspect):
            return False

        if solidity < 0.22:
            return False

        foot_uv = (float(x1 + bw * 0.5), float(y2))
        roi_poly = np.asarray(calibration.near_court_roi_px, dtype=np.int32).reshape(-1, 2)
        if cv2.pointPolygonTest(roi_poly, foot_uv, False) < 0:
            return False

        if calibration.homography_img_to_court is not None:
            x_m, y_m = _project_point_to_court(foot_uv, calibration.homography_img_to_court)
            if y_m < (self.net_y_m - 0.25):
                return False
            if not (self.roi_x_min_m - 0.35 <= x_m <= self.roi_x_max_m + 0.35):
                return False
            if not (self.roi_y_min_m - 0.30 <= y_m <= self.roi_y_max_m + 0.50):
                return False

        return True

    def _score_candidate(
        self,
        box: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
        motion_ratio: float,
        base_conf: float,
    ) -> float:
        """Score a candidate near-court player bbox using motion, size plausibility, and IoU continuity."""
        h_img, w_img = frame_shape
        x1, y1, x2, y2 = box
        bw = x2 - x1
        bh = y2 - y1
        area_ratio = (bw * bh) / float(max(1, h_img * w_img))

        # Typical near-court player occupies ~1.5% - 6% of frame area
        area_score = float(np.exp(-((area_ratio - 0.03) / 0.04) ** 2))

        # Horizontal centrality near court center (broadcast camera is centered)
        cx_norm = ((x1 + x2) * 0.5) / float(max(1, w_img))
        center_score = max(0.0, 1.0 - abs(cx_norm - 0.5) * 1.4)

        iou_score = 0.0
        if self._last_bbox is not None:
            iou_score = compute_iou(
                (float(x1), float(y1), float(x2), float(y2)),
                tuple(float(v) for v in self._last_bbox),
            )

        return (
            0.35 * base_conf
            + 0.25 * area_score
            + 0.15 * center_score
            + 0.25 * max(iou_score, motion_ratio)
        )

    def _detect_opencv_hybrid(
        self, frame_bgr: np.ndarray, calibration: CourtCalibration
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        h_img, w_img = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        _, expanded_roi = self._build_roi_masks((h_img, w_img), calibration.near_court_roi_px)
        mat_mask = self._build_court_mat_mask(green_mask, expanded_roi)
        search_mask = cv2.bitwise_and(expanded_roi, mat_mask)

        # Inverse-green foreground inside court mat + near-court expanded ROI
        non_green = cv2.bitwise_and(cv2.bitwise_not(green_mask), search_mask)
        k_open_sz = self._odd_kernel(min(h_img, w_img) * 0.015, minimum=5)
        k_close_sz = self._odd_kernel(min(h_img, w_img) * 0.028, minimum=11)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_sz, k_close_sz))

        appearance_mask = cv2.morphologyEx(non_green, cv2.MORPH_OPEN, k_open)
        appearance_mask = cv2.morphologyEx(appearance_mask, cv2.MORPH_CLOSE, k_close)

        # MOG2 motion fusion
        fg_raw = self._bg_subtractor.apply(frame_bgr)
        self._frame_count += 1
        motion_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        motion_ready = self._frame_count >= 5
        if motion_ready:
            fg_roi = cv2.bitwise_and(fg_raw, expanded_roi)
            k_m_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            motion_mask = cv2.morphologyEx(fg_roi, cv2.MORPH_OPEN, k_m_open)
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, k_close)

        if motion_ready and np.count_nonzero(motion_mask) > 0:
            fused_mask = cv2.bitwise_or(appearance_mask, motion_mask)
        else:
            fused_mask = appearance_mask

        contours, _ = cv2.findContours(fused_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_box: Optional[Tuple[int, int, int, int]] = None
        best_score: float = -1.0
        best_conf: float = 0.0

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            box = (x, y, x + bw, y + bh)
            area = float(cv2.contourArea(cnt))
            solidity = area / float(max(1, bw * bh))

            if not self._is_valid_near_court_candidate(box, (h_img, w_img), calibration, solidity):
                continue

            motion_ratio = 0.0
            if motion_ready:
                roi_m = motion_mask[y : y + bh, x : x + bw]
                motion_ratio = float(np.count_nonzero(roi_m)) / float(max(1, bw * bh))

            # Confidence blends silhouette solidity, aspect plausibility, and motion support
            aspect = bh / float(max(1, bw))
            aspect_score = max(0.0, 1.0 - abs(aspect - 1.8) / 2.2)
            base_conf = min(1.0, 0.45 + 0.30 * min(1.0, solidity) + 0.25 * aspect_score)
            if motion_ready:
                base_conf = min(1.0, 0.75 * base_conf + 0.25 * min(1.0, motion_ratio * 2.0))

            score = self._score_candidate(box, (h_img, w_img), motion_ratio, base_conf)
            if score > best_score:
                best_score = score
                best_box = box
                best_conf = base_conf

        if best_box is None:
            return None
        return best_box, float(np.clip(best_conf, 0.05, 0.99))

    def _detect_yolo(
        self, frame_bgr: np.ndarray, calibration: CourtCalibration
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        if self._yolo_model is None:
            return None
        h_img, w_img = frame_bgr.shape[:2]
        results = self._yolo_model.predict(
            frame_bgr, classes=[0], conf=self.yolo_conf, verbose=False
        )
        if not results:
            return None

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        best_box: Optional[Tuple[int, int, int, int]] = None
        best_score: float = -1.0
        best_conf: float = 0.0

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        for xyxy, conf in zip(xyxy_arr, conf_arr):
            x1 = max(0, int(round(xyxy[0])))
            y1 = max(0, int(round(xyxy[1])))
            x2 = min(w_img, int(round(xyxy[2])))
            y2 = min(h_img, int(round(xyxy[3])))
            box = (x1, y1, x2, y2)
            if not self._is_valid_near_court_candidate(box, (h_img, w_img), calibration):
                continue
            score = self._score_candidate(box, (h_img, w_img), motion_ratio=0.5, base_conf=float(conf))
            if score > best_score:
                best_score = score
                best_box = box
                best_conf = float(conf)

        if best_box is None:
            return None
        return best_box, float(np.clip(best_conf, 0.05, 0.99))

    def _smooth_and_pad(
        self, raw_box: Tuple[int, int, int, int], frame_shape: Tuple[int, int]
    ) -> Tuple[int, int, int, int]:
        """Apply IoU-gated EMA smoothing and crop_pad_ratio padding."""
        h_img, w_img = frame_shape
        raw_arr = np.array(raw_box, dtype=np.float32)

        if self._ema_bbox is not None:
            iou = compute_iou(
                tuple(float(v) for v in self._ema_bbox),
                tuple(float(v) for v in raw_arr),
            )
            if iou >= self.min_iou_match:
                smoothed = self.ema_alpha * raw_arr + (1.0 - self.ema_alpha) * self._ema_bbox
            else:
                smoothed = raw_arr
        else:
            smoothed = raw_arr

        self._ema_bbox = smoothed
        sx1, sy1, sx2, sy2 = [int(round(v)) for v in smoothed]
        self._last_bbox = (
            max(0, min(w_img - 1, sx1)),
            max(0, min(h_img - 1, sy1)),
            max(1, min(w_img, sx2)),
            max(1, min(h_img, sy2)),
        )
        self._lost_frames = 0

        bx1, by1, bx2, by2 = self._last_bbox
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)
        pad_x = int(round(bw * self.crop_pad_ratio))
        pad_y = int(round(bh * self.crop_pad_ratio))

        px1 = max(0, bx1 - pad_x)
        py1 = max(0, by1 - pad_y)
        px2 = min(w_img, bx2 + pad_x)
        py2 = min(h_img, by2 + pad_y)
        return (px1, py1, px2, py2)

    def update(
        self, frame_bgr: np.ndarray, calibration: CourtCalibration
    ) -> Optional[PlayerDetection]:
        """Detect & track the single near-court player in ``frame_bgr``."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        if self.backend_name == "yolo":
            det_res = self._detect_yolo(frame_bgr, calibration)
        else:
            det_res = self._detect_opencv_hybrid(frame_bgr, calibration)

        if det_res is None:
            self._lost_frames += 1
            if self._lost_frames > self.max_lost_frames:
                self._ema_bbox = None
                self._last_bbox = None
            return None

        raw_box, conf = det_res
        padded_box = self._smooth_and_pad(raw_box, frame_bgr.shape[:2])
        x1, y1, x2, y2 = padded_box
        if x2 <= x1 or y2 <= y1:
            return None

        crop_bgr = frame_bgr[y1:y2, x1:x2].copy()
        return PlayerDetection(
            bbox_xyxy=padded_box,
            confidence=conf,
            track_id=1,
            crop_bgr=crop_bgr,
        )
