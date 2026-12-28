"""CLI tool to extract near-court player crops from training videos (TV3).

Extracts player bounding-box crops into ``data/crops/`` and generates
``crops_manifest.csv`` with frame stride, SceneFilter validation, and
static/duplicate frame filtering so TV4 has clean training samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

# Allow running directly via `python scripts/extract_crops.py`
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.interfaces import CourtCalibration  # noqa: E402
from src.player_tracker import NearCourtPlayerTracker  # noqa: E402
from src.scene_filter import SceneFilter  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MANIFEST_FIELDS = [
    "crop_filename",
    "crop_path",
    "video_name",
    "frame_idx",
    "timestamp_sec",
    "x1",
    "y1",
    "x2",
    "y2",
    "width",
    "height",
    "confidence",
    "motion_score",
]


def _load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_fallback_calibration(
    frame_bgr: np.ndarray,
    config: Dict,
    manual_corners: Optional[np.ndarray] = None,
) -> CourtCalibration:
    """Build CourtCalibration using TV2 if available, or green-court/config fallback."""
    if manual_corners is None:
        try:
            from src.court_detector import calibrate_court  # type: ignore

            return calibrate_court(frame_bgr, config, mode="auto")
        except Exception:
            pass

    h, w = frame_bgr.shape[:2]
    if manual_corners is not None and len(manual_corners) == 4:
        corners = np.asarray(manual_corners, dtype=np.float32).reshape(4, 2)
        method = "click"
    else:
        corners = np.array(
            [
                [w * 0.27, h * 0.42],
                [w * 0.73, h * 0.42],
                [w * 0.85, h * 0.92],
                [w * 0.15, h * 0.92],
            ],
            dtype=np.float32,
        )
        method = "fallback_ratio"

    cw = float(config["court"]["width_m"])
    cl = float(config["court"]["length_m"])
    dst = np.array([[0.0, 0.0], [cw, 0.0], [cw, cl], [0.0, cl]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners, dst)
    H_inv = cv2.getPerspectiveTransform(dst, corners)

    roi_cfg = config["near_court_roi"]
    roi_m = np.array(
        [
            [roi_cfg["x_min_m"], roi_cfg["y_min_m"]],
            [roi_cfg["x_max_m"], roi_cfg["y_min_m"]],
            [roi_cfg["x_max_m"], roi_cfg["y_max_m"]],
            [roi_cfg["x_min_m"], roi_cfg["y_max_m"]],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    roi_px = cv2.perspectiveTransform(roi_m, H_inv).reshape(-1, 2).astype(np.int32)
    return CourtCalibration(
        corners_px=corners,
        homography_img_to_court=H,
        homography_court_to_img=H_inv,
        near_court_roi_px=roi_px,
        method=method,
    )


def _compute_crop_signature(crop_bgr: np.ndarray) -> np.ndarray:
    """Normalized 64x128 grayscale crop signature for duplicate/static frame filtering."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA)


def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _find_reference_court_frame(cap: cv2.VideoCapture, config: Dict, fps: float, fallback_frame: np.ndarray) -> np.ndarray:
    """Scan up to first 30 seconds to find a valid court frame for calibration."""
    sf_probe = SceneFilter(config)
    min_green = float(config.get("scene_filter", {}).get("min_green_ratio", 0.35))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps)))
    max_scan = min(total_frames, int(round(fps * 30)))
    for idx in range(0, max_scan, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        green_ratio, _ = sf_probe.calibrate(frame)
        if green_ratio >= min_green:
            return frame
    return fallback_frame


def extract_crops_from_video(
    video_path: str,
    config: Dict,
    output_dir: str,
    stride: int = 5,
    min_motion_diff: float = 4.0,
    min_bbox_shift: float = 3.0,
    backend: str = "auto",
    manual_corners: Optional[np.ndarray] = None,
    max_crops: int = 0,
    calibration: Optional[CourtCalibration] = None,
) -> List[Dict]:
    """Extract deduplicated near-court player crops from a single video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError(f"Failed to read first frame from video: {video_path}")

    ref_frame = _find_reference_court_frame(cap, config, fps, first_frame)
    if calibration is not None:
        calib = calibration
    else:
        try:
            from src.court_detector import calibrate_court
            mode = "click" if manual_corners is not None else "auto"
            calib = calibrate_court(ref_frame, config, mode=mode, manual_corners=manual_corners)
        except Exception:
            calib = build_fallback_calibration(ref_frame, config, manual_corners)

    scene_filter = SceneFilter(config)
    scene_filter.calibrate(ref_frame, calib.corners_px)

    tracker = NearCourtPlayerTracker(config, backend=backend)
    os.makedirs(output_dir, exist_ok=True)
    video_name = Path(video_path).name
    video_stem = Path(video_path).stem

    rows: List[Dict] = []
    prev_sig: Optional[np.ndarray] = None
    prev_center: Optional[Tuple[float, float]] = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    stride = max(1, int(stride))

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        current_idx = frame_idx
        frame_idx += 1

        is_main, _, _ = scene_filter.check_frame(frame)
        if not is_main:
            continue

        # Update tracker continuously so MOG2 + EMA stay accurate across frames
        det = tracker.update(frame, calib)
        if det is None or det.crop_bgr is None or det.crop_bgr.size == 0:
            continue

        if current_idx % stride != 0:
            continue

        sig = _compute_crop_signature(det.crop_bgr)
        center = _bbox_center(det.bbox_xyxy)

        motion_score = 999.0
        if prev_sig is not None and prev_center is not None:
            motion_score = float(np.mean(cv2.absdiff(sig, prev_sig)))
            shift = float(np.hypot(center[0] - prev_center[0], center[1] - prev_center[1]))
            if motion_score < min_motion_diff and shift < min_bbox_shift:
                continue

        crop_filename = f"{video_stem}_f{current_idx:06d}.jpg"
        crop_path = os.path.join(output_dir, crop_filename)
        cv2.imwrite(crop_path, det.crop_bgr)

        x1, y1, x2, y2 = det.bbox_xyxy
        rows.append(
            {
                "crop_filename": crop_filename,
                "crop_path": crop_path.replace("\\", "/"),
                "video_name": video_name,
                "frame_idx": current_idx,
                "timestamp_sec": round(current_idx / max(fps, 1e-6), 3),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": x2 - x1,
                "height": y2 - y1,
                "confidence": round(float(det.confidence), 4),
                "motion_score": round(motion_score if prev_sig is not None else 0.0, 3),
            }
        )
        prev_sig = sig
        prev_center = center

        if max_crops > 0 and len(rows) >= max_crops:
            break

    cap.release()
    return rows


def write_manifest(rows: List[Dict], manifest_path: str, append: bool = False) -> None:
    """Write extracted crop records to ``crops_manifest.csv``."""
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    file_exists = os.path.exists(manifest_path) and os.path.getsize(manifest_path) > 0
    mode = "a" if (append and file_exists) else "w"
    with open(manifest_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def _collect_video_paths(input_path: str) -> List[str]:
    p = Path(input_path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        videos = [
            str(child)
            for child in sorted(p.iterdir())
            if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
        ]
        return videos
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract near-court player crops from training videos (TV3)"
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to a training video file or directory of training videos",
    )
    parser.add_argument(
        "--config",
        default="configs/court_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--output-dir",
        default="data/crops",
        help="Directory to save extracted player crops",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Output CSV manifest path (default: <output-dir>/crops_manifest.csv)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Save at most one crop every N frames (default: 5)",
    )
    parser.add_argument(
        "--min-motion-diff",
        type=float,
        default=4.0,
        help="Minimum grayscale crop diff to skip static duplicate frames (default: 4.0)",
    )
    parser.add_argument(
        "--min-bbox-shift",
        type=float,
        default=3.0,
        help="Minimum bbox center shift in pixels to skip static duplicate frames (default: 3.0)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "opencv_hybrid", "yolo"],
        default="auto",
        help="Player detector backend (default: auto)",
    )
    parser.add_argument(
        "--corners",
        default=None,
        help="Optional JSON file with 4 court corners [[x,y], ...]",
    )
    parser.add_argument(
        "--max-crops",
        type=int,
        default=0,
        help="Optional maximum crops per video (0 = unlimited)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing crops_manifest.csv instead of overwriting",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    config = _load_config(args.config)
    manual_corners = None
    if args.corners and os.path.exists(args.corners):
        with open(args.corners, "r", encoding="utf-8") as f:
            manual_corners = np.array(json.load(f), dtype=np.float32)

    videos = _collect_video_paths(args.video)
    if not videos:
        raise FileNotFoundError(f"No video files found in: {args.video}")

    all_rows: List[Dict] = []
    for vpath in videos:
        rows = extract_crops_from_video(
            video_path=vpath,
            config=config,
            output_dir=args.output_dir,
            stride=args.stride,
            min_motion_diff=args.min_motion_diff,
            min_bbox_shift=args.min_bbox_shift,
            backend=args.backend,
            manual_corners=manual_corners,
            max_crops=args.max_crops,
        )
        print(f"[{Path(vpath).name}] Extracted {len(rows)} crops -> {args.output_dir}")
        all_rows.extend(rows)

    manifest_path = args.manifest or os.path.join(args.output_dir, "crops_manifest.csv")
    write_manifest(all_rows, manifest_path, append=args.append)
    print(f"Saved manifest ({len(all_rows)} rows): {manifest_path}")


if __name__ == "__main__":
    main()
