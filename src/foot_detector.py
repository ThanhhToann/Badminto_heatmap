"""Stage 2: Custom Foot Localization & Jump Classification (TV4).

Strictly NO pre-built pose estimation libraries (MediaPipe, OpenPose, MMPose,
YOLO-Pose). Uses our self-designed & trained FootJumpNet via:
  1. ONNX Runtime via OpenCV DNN (`cv2.dnn.readNetFromONNX`) — zero PyTorch dependency.
  2. Optional PyTorch `.pt` checkpoint inference (if `torch` is installed).
  3. OpenCV lower-body / shoe foreground fallback (`is_fallback=True`) when no
     trained weights file is present yet.
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.interfaces import FootPrediction, PlayerDetection

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

# Shared normalization constants (must match scripts/train_foot_jump.py & Colab notebook)
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_crop_bgr(
    crop_bgr: np.ndarray, input_width: int = 128, input_height: int = 256
) -> np.ndarray:
    """Resize BGR crop to (W, H), convert to normalized RGB NCHW float32 tensor."""
    resized = cv2.resize(crop_bgr, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - NORM_MEAN) / NORM_STD
    blob = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(blob, dtype=np.float32)


class FootJumpDetector:
    """Stage 2 custom foot coordinate & jump state estimator (TV4)."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or {}
        foot_cfg = self.config.get("foot_detector", {})
        court_color = self.config.get("court_color", {})

        self.input_width = int(foot_cfg.get("input_width", 128))
        self.input_height = int(foot_cfg.get("input_height", 256))
        self.jump_threshold = float(foot_cfg.get("jump_threshold", 0.50))
        self.default_weights_onnx = str(
            foot_cfg.get("default_weights_onnx", "models/foot_jump_v2.onnx")
        )
        self.default_weights_pt = str(
            foot_cfg.get("default_weights_pt", "models/foot_jump_v2.pt")
        )

        self.hsv_green_lower = np.array(
            court_color.get("hsv_green_lower", [32, 40, 40]), dtype=np.uint8
        )
        self.hsv_green_upper = np.array(
            court_color.get("hsv_green_upper", [92, 255, 255]), dtype=np.uint8
        )

        self.backend: str = "fallback"
        self.weights_path: Optional[str] = None
        self._onnx_net: Optional[Any] = None
        self._pt_model: Optional[Any] = None
        self._pt_device: str = "cpu"

        self._init_backend(weights_path)

    @property
    def is_fallback(self) -> bool:
        """True only when trained weights are not loaded and OpenCV heuristic is active."""
        return self.backend == "fallback"

    def _init_backend(self, weights_path: Optional[str]) -> None:
        resolved = self._resolve_weights_path(weights_path)
        if resolved is None:
            self.backend = "fallback"
            return

        ext = os.path.splitext(resolved)[1].lower()
        if ext == ".onnx":
            try:
                self._onnx_net = cv2.dnn.readNetFromONNX(resolved)
                self.backend = "onnx"
                self.weights_path = resolved
                return
            except Exception as exc:
                warnings.warn(
                    f"Failed to load ONNX weights '{resolved}' ({exc}); using fallback.",
                    RuntimeWarning,
                )
                self.backend = "fallback"
                return

        if ext in (".pt", ".pth"):
            if not _HAS_TORCH:
                warnings.warn(
                    f"Cannot load PyTorch weights '{resolved}' because torch is not installed; "
                    "using OpenCV fallback.",
                    RuntimeWarning,
                )
                self.backend = "fallback"
                return
            try:
                self._load_pytorch_checkpoint(resolved)
                self.backend = "pytorch"
                self.weights_path = resolved
                return
            except Exception as exc:
                warnings.warn(
                    f"Failed to load PyTorch weights '{resolved}' ({exc}); using fallback.",
                    RuntimeWarning,
                )
                self.backend = "fallback"
                return

        warnings.warn(
            f"Unsupported weights extension for '{resolved}'; using OpenCV fallback.",
            RuntimeWarning,
        )
        self.backend = "fallback"

    def _resolve_weights_path(self, weights_path: Optional[str]) -> Optional[str]:
        if weights_path is not None:
            if os.path.isfile(weights_path):
                return weights_path
            warnings.warn(
                f"Weights file not found: '{weights_path}'. Falling back to OpenCV estimator.",
                RuntimeWarning,
            )
            return None

        if os.path.isfile(self.default_weights_onnx):
            return self.default_weights_onnx
        if _HAS_TORCH and os.path.isfile(self.default_weights_pt):
            return self.default_weights_pt
        return None

    def _load_pytorch_checkpoint(self, pt_path: str) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from scripts.train_foot_jump import FootJumpNet

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        model = FootJumpNet()
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        self._pt_model = model
        self._pt_device = device

    @staticmethod
    def _extract_crop(
        detection: PlayerDetection, frame_bgr: Optional[np.ndarray]
    ) -> np.ndarray:
        if detection.crop_bgr is not None and detection.crop_bgr.size > 0:
            return detection.crop_bgr

        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError(
                "Either detection.crop_bgr or a valid frame_bgr must be provided."
            )

        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = detection.bbox_xyxy
        cx1 = max(0, min(fw - 1, int(round(x1))))
        cy1 = max(0, min(fh - 1, int(round(y1))))
        cx2 = max(cx1 + 1, min(fw, int(round(x2))))
        cy2 = max(cy1 + 1, min(fh, int(round(y2))))
        return frame_bgr[cy1:cy2, cx1:cx2]

    def _predict_onnx(self, crop_bgr: np.ndarray) -> Tuple[float, float, float, float]:
        blob = preprocess_crop_bgr(crop_bgr, self.input_width, self.input_height)
        self._onnx_net.setInput(blob)
        raw_out = self._onnx_net.forward()

        if isinstance(raw_out, (list, tuple)) and len(raw_out) >= 2:
            coords = np.asarray(raw_out[0]).reshape(-1)
            logit_or_prob = float(np.asarray(raw_out[1]).reshape(-1)[0])
            x_rel, y_rel = float(coords[0]), float(coords[1])
            jump_prob = (
                logit_or_prob
                if 0.0 <= logit_or_prob <= 1.0
                else float(1.0 / (1.0 + np.exp(-logit_or_prob)))
            )
        else:
            vec = np.asarray(raw_out, dtype=np.float32).reshape(-1)
            if vec.size < 3:
                raise RuntimeError(f"Unexpected ONNX output shape: {np.asarray(raw_out).shape}")
            x_rel = float(vec[0])
            y_rel = float(vec[1])
            jump_prob = float(vec[2])

        x_rel = float(np.clip(x_rel, 0.0, 1.0))
        y_rel = float(np.clip(y_rel, 0.0, 1.0))
        jump_prob = float(np.clip(jump_prob, 0.0, 1.0))
        confidence = float(0.60 + 0.40 * abs(2.0 * jump_prob - 1.0))
        return x_rel, y_rel, jump_prob, confidence

    def _predict_pytorch(self, crop_bgr: np.ndarray) -> Tuple[float, float, float, float]:
        blob = preprocess_crop_bgr(crop_bgr, self.input_width, self.input_height)
        tensor = torch.from_numpy(blob).to(self._pt_device)
        with torch.no_grad():
            coords, jump_logit = self._pt_model(tensor)
            jump_prob = float(torch.sigmoid(jump_logit).reshape(-1)[0].item())
            x_rel = float(coords[0, 0].item())
            y_rel = float(coords[0, 1].item())

        x_rel = float(np.clip(x_rel, 0.0, 1.0))
        y_rel = float(np.clip(y_rel, 0.0, 1.0))
        jump_prob = float(np.clip(jump_prob, 0.0, 1.0))
        confidence = float(0.60 + 0.40 * abs(2.0 * jump_prob - 1.0))
        return x_rel, y_rel, jump_prob, confidence

    def _predict_fallback(self, crop_bgr: np.ndarray) -> Tuple[float, float, float, float]:
        """OpenCV lower-region shoe/foot estimator used before trained weights exist."""
        ch, cw = crop_bgr.shape[:2]
        if ch < 4 or cw < 4:
            return 0.50, 0.90, 0.10, 0.25

        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, self.hsv_green_lower, self.hsv_green_upper)
        fg_mask = cv2.bitwise_not(green_mask)

        # Suppress thin court lines / isolated speckles while keeping shoes & ankles
        k_open = np.ones((3, 3), dtype=np.uint8)
        k_close = np.ones((5, 5), dtype=np.uint8)
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, k_close)

        y_start = int(0.60 * ch)
        y_end = max(y_start + 1, int(0.98 * ch))
        lower_fg = fg_clean[y_start:y_end, :]

        ys_local, xs = np.where(lower_fg > 0)
        if ys_local.size < 15:
            return 0.50, 0.90, 0.10, 0.25

        ys = ys_local.astype(np.float32) + float(y_start)
        xs_f = xs.astype(np.float32)

        y_sole = float(np.percentile(ys, 92))
        near_sole_mask = ys >= (y_sole - 0.22 * ch)
        if np.sum(near_sole_mask) >= 10:
            xs_band = xs_f[near_sole_mask]
            ys_band = ys[near_sole_mask]
            # Midpoint of low/high horizontal percentiles handles both split-stance and narrow-stance feet
            x_foot = 0.5 * (float(np.percentile(xs_band, 15)) + float(np.percentile(xs_band, 85)))
            y_foot = float(np.percentile(ys_band, 65))
        else:
            x_foot = float(np.median(xs_f))
            y_foot = y_sole - 0.04 * ch
        x_rel = float(np.clip(x_foot / float(cw), 0.05, 0.95))
        y_rel = float(np.clip(y_foot / float(ch), 0.55, 0.97))

        # Heuristic jump indicator: clear green court gap beneath feet + elevated y_rel
        sole_row = min(ch - 1, max(0, int(round(y_sole))))
        below_green = green_mask[sole_row:, :]
        green_below_ratio = (
            float(np.mean(below_green > 0)) if below_green.size > 0 else 0.0
        )
        if y_rel < 0.78 and green_below_ratio > 0.65:
            jump_prob = float(np.clip(0.55 + (0.78 - y_rel) * 1.5, 0.55, 0.80))
        else:
            jump_prob = float(np.clip(0.08 + max(0.0, 0.88 - y_rel) * 0.8, 0.05, 0.30))

        return x_rel, y_rel, jump_prob, 0.45

    def predict(
        self,
        detection: PlayerDetection,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> FootPrediction:
        """Predict foot midpoint (u, v) in full-frame pixels and jump status."""
        crop_bgr = self._extract_crop(detection, frame_bgr)

        if self.backend == "onnx":
            x_rel, y_rel, jump_prob, confidence = self._predict_onnx(crop_bgr)
        elif self.backend == "pytorch":
            x_rel, y_rel, jump_prob, confidence = self._predict_pytorch(crop_bgr)
        else:
            x_rel, y_rel, jump_prob, confidence = self._predict_fallback(crop_bgr)

        x1, y1, x2, y2 = detection.bbox_xyxy
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        foot_u = float(x1 + x_rel * bw)
        foot_v = float(y1 + y_rel * bh)
        is_jumping = bool(jump_prob >= self.jump_threshold)

        return FootPrediction(
            foot_uv_px=(foot_u, foot_v),
            foot_rel_in_crop=(x_rel, y_rel),
            is_jumping=is_jumping,
            jump_prob=jump_prob,
            confidence=confidence,
            is_fallback=self.is_fallback,
        )
