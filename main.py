"""Main entrypoint for Badminton Realtime Heatmap Pipeline (TV1 - Leader).

Integrates:
  - TV1: SceneFilter (replay / non-court scene rejection) + CLI + End-to-End loop
  - TV2: court_detector, homography, heatmap_engine
  - TV3: player_tracker (Stage 1: near-court single player detection & tracking)
  - TV4: foot_detector (Stage 2: custom FootJumpNet — NO MediaPipe/pre-built pose!)
  - TV5: jump_handler (jump parallax correction & trajectory smoothing)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.interfaces import (
    CourtCalibration,
    CourtPositionSample,
    FootPrediction,
    PlayerDetection,
)
from src.scene_filter import SceneFilter


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Graceful fallback adapters (used ONLY if a teammate's module is not ready yet)
# ---------------------------------------------------------------------------
def _fallback_build_calibration(frame_bgr: np.ndarray, config: Dict) -> CourtCalibration:
    h, w = frame_bgr.shape[:2]
    corners = np.array(
        [
            [w * 0.27, h * 0.42],
            [w * 0.73, h * 0.42],
            [w * 0.85, h * 0.92],
            [w * 0.15, h * 0.92],
        ],
        dtype=np.float32,
    )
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
        method="fallback_stub",
    )


def _project_point(uv_px: Tuple[float, float], H: np.ndarray) -> Tuple[float, float]:
    pt = np.array([[[float(uv_px[0]), float(uv_px[1])]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)[0, 0]
    return float(out[0]), float(out[1])


class _FallbackHeatmapEngine:
    def __init__(self, config: Dict) -> None:
        self.scale = int(config["heatmap"].get("scale_px_per_m", 50))
        self.w = int(round(float(config["court"]["width_m"]) * self.scale))
        self.h = int(round(float(config["court"]["length_m"]) * self.scale))
        self.acc = np.zeros((self.h, self.w), dtype=np.float32)
        self.samples = 0

    def update(self, sample: CourtPositionSample) -> None:
        if not sample.accepted_for_heatmap:
            return
        x_px = int(round(sample.filtered_xy_m[0] * self.scale))
        y_px = int(round(sample.filtered_xy_m[1] * self.scale))
        if 0 <= x_px < self.w and 0 <= y_px < self.h:
            cv2.circle(self.acc, (x_px, y_px), max(6, self.scale // 4), float(max(sample.dt_sec, 0.03)), -1)
            self.samples += 1

    def render_heatmap_2d(
        self, current_xy_m: Optional[Tuple[float, float]] = None, is_jumping: bool = False
    ) -> np.ndarray:
        canvas = np.full((self.h, self.w, 3), (45, 110, 55), dtype=np.uint8)
        cv2.rectangle(canvas, (2, 2), (self.w - 3, self.h - 3), (255, 255, 255), 2)
        cv2.line(canvas, (0, self.h // 2), (self.w, self.h // 2), (255, 255, 255), 2)
        if np.max(self.acc) > 0:
            blurred = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=12)
            norm = np.clip(blurred / (np.max(blurred) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
            color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
            mask = norm > 10
            canvas[mask] = cv2.addWeighted(canvas, 0.35, color, 0.65, 0)[mask]
        if current_xy_m is not None:
            cx = int(round(current_xy_m[0] * self.scale))
            cy = int(round(current_xy_m[1] * self.scale))
            clr = (0, 165, 255) if is_jumping else (0, 255, 255)
            cv2.circle(canvas, (cx, cy), 6, clr, -1)
        return canvas

    def render_side_by_side(
        self,
        annotated_frame: np.ndarray,
        current_xy_m: Optional[Tuple[float, float]],
        is_jumping: bool,
        elapsed_sec: float,
        is_paused: bool,
        status_text: str = "",
    ) -> np.ndarray:
        hm = self.render_heatmap_2d(current_xy_m, is_jumping)
        target_h = annotated_frame.shape[0]
        new_w = int(round(hm.shape[1] * (target_h / hm.shape[0])))
        hm_resized = cv2.resize(hm, (new_w, target_h))
        combined = np.hstack([annotated_frame, hm_resized])
        lbl = f"TIME {int(elapsed_sec // 60):02d}:{int(elapsed_sec % 60):02d} | {'PAUSED' if is_paused else 'LIVE'} {status_text}"
        cv2.putText(combined, lbl, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        return combined

    def get_zone_stats(self) -> Dict:
        return {"samples": self.samples, "engine": "fallback_stub"}

    def save_summary(self, output_dir: str) -> Dict:
        os.makedirs(output_dir, exist_ok=True)
        out_img = os.path.join(output_dir, "heatmap_summary.png")
        cv2.imwrite(out_img, self.render_heatmap_2d())
        return {"heatmap_image": out_img, **self.get_zone_stats()}


def _load_modules():
    """Dynamically load TV2, TV3, TV4, TV5 modules if available."""
    mods = {}
    for key, mod_name in [
        ("court_detector", "src.court_detector"),
        ("homography", "src.homography"),
        ("heatmap_engine", "src.heatmap_engine"),
        ("player_tracker", "src.player_tracker"),
        ("foot_detector", "src.foot_detector"),
        ("jump_handler", "src.jump_handler"),
    ]:
        try:
            mods[key] = __import__(mod_name, fromlist=["*"])
        except ImportError:
            mods[key] = None
    return mods


def run_synthetic_demo(config: Dict, output_dir: str) -> Dict:
    """Smoke-test pipeline end-to-end on reference_camera_angle.jpg with simulated motion."""
    ref_path = config["scope"]["reference_image"]
    frame = cv2.imread(ref_path)
    if frame is None:
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    mods = _load_modules()
    if mods["court_detector"] is not None:
        calib = mods["court_detector"].calibrate_court(frame, config, mode="auto")
    else:
        calib = _fallback_build_calibration(frame, config)

    scene_filter = SceneFilter(config)
    scene_filter.calibrate(frame, calib.corners_px)
    is_main, score, reason = scene_filter.check_frame(frame)

    if mods["heatmap_engine"] is not None:
        hm_engine = mods["heatmap_engine"].RealtimeHeatmapEngine(config)
    else:
        hm_engine = _FallbackHeatmapEngine(config)

    jump_filter = (
        mods["jump_handler"].JumpTrajectoryFilter(config)
        if mods["jump_handler"] is not None
        else None
    )

    # Simulate 30 seconds of near-court player movement (with 2 jump spikes)
    dt = 0.1
    last_xy = (3.05, 10.2)
    for i in range(300):
        t = i * dt
        x_m = 3.05 + 1.8 * math.sin(t * 0.8)
        y_m = 10.2 + 1.9 * math.cos(t * 0.55)
        jumping = (50 <= i <= 55) or (160 <= i <= 165)
        raw_xy = (x_m, y_m - 1.4 if jumping else y_m)  # simulate parallax jump shift
        foot_pred = FootPrediction(
            foot_uv_px=(512.0, 420.0),
            foot_rel_in_crop=(0.5, 0.95),
            is_jumping=jumping,
            jump_prob=0.92 if jumping else 0.05,
            confidence=0.9,
            is_fallback=True,
        )
        if jump_filter is not None:
            sample = jump_filter.update(t, raw_xy, foot_pred)
        else:
            sample = CourtPositionSample(
                timestamp_sec=t,
                dt_sec=dt,
                raw_xy_m=raw_xy,
                filtered_xy_m=last_xy if jumping else raw_xy,
                is_jumping=jumping,
                accepted_for_heatmap=not jumping,
            )
        last_xy = sample.filtered_xy_m
        hm_engine.update(sample)

    annotated = frame.copy()
    cv2.polylines(annotated, [calib.corners_px.astype(np.int32)], True, (0, 255, 0), 2)
    cv2.polylines(annotated, [calib.near_court_roi_px.astype(np.int32)], True, (255, 200, 0), 2)
    side_by_side = hm_engine.render_side_by_side(
        annotated, last_xy, False, 30.0, not is_main, f"({reason})"
    )

    os.makedirs(output_dir, exist_ok=True)
    preview_path = os.path.join(output_dir, "tv1_synthetic_side_by_side.png")
    cv2.imwrite(preview_path, side_by_side)
    summary = hm_engine.save_summary(output_dir)
    return {
        "is_main_angle": is_main,
        "scene_score": round(score, 3),
        "reason": reason,
        "preview_path": preview_path,
        "summary": summary,
    }


def run_video_pipeline(args: argparse.Namespace, config: Dict) -> None:
    mods = _load_modules()
    missing = [k for k in ("court_detector", "heatmap_engine", "player_tracker", "foot_detector", "jump_handler") if mods[k] is None]
    if missing:
        raise RuntimeError(f"Missing teammate modules for full video mode: {missing}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read first frame from video.")

    # Scan up to 30s to avoid calibrating on a black/intro frame
    ref_frame = first_frame
    sf_probe = SceneFilter(config)
    min_green = float(config.get("scene_filter", {}).get("min_green_ratio", 0.35))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    for idx in range(0, min(total_frames, int(round(fps * 30))), max(1, int(round(fps)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok_p, f_p = cap.read()
        if ok_p and f_p is not None:
            gr, _ = sf_probe.calibrate(f_p)
            if gr >= min_green:
                ref_frame = f_p
                break

    manual_corners = None
    if args.corners and os.path.exists(args.corners):
        with open(args.corners, "r", encoding="utf-8") as f:
            manual_corners = np.array(json.load(f), dtype=np.float32)

    calib = mods["court_detector"].calibrate_court(
        ref_frame, config, mode=args.court_mode, manual_corners=manual_corners
    )
    scene_filter = SceneFilter(config)
    scene_filter.calibrate(ref_frame, calib.corners_px)

    tracker = mods["player_tracker"].NearCourtPlayerTracker(config, backend="auto")
    foot_detector = mods["foot_detector"].FootJumpDetector(weights_path=args.weights, config=config)
    jump_filter = mods["jump_handler"].JumpTrajectoryFilter(config)
    hm_engine = mods["heatmap_engine"].RealtimeHeatmapEngine(config)
    project_fn = (
        mods["homography"].project_point_to_court
        if mods["homography"] is not None
        else _project_point
    )

    os.makedirs(args.output_dir, exist_ok=True)
    writer = None
    frame_idx = 0
    active_elapsed_sec = 0.0
    last_xy: Optional[Tuple[float, float]] = None
    last_jump = False
    t_start = time.perf_counter()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        timestamp_sec = frame_idx / fps
        frame_idx += 1

        is_main, _, reason = scene_filter.check_frame(frame)
        annotated = frame.copy()
        cv2.polylines(annotated, [calib.corners_px.astype(np.int32)], True, (0, 255, 0), 2)

        if is_main:
            det: Optional[PlayerDetection] = tracker.update(frame, calib)
            if det is not None:
                x1, y1, x2, y2 = det.bbox_xyxy
                foot_pred: FootPrediction = foot_detector.predict(det, frame)
                raw_xy = project_fn(foot_pred.foot_uv_px, calib.homography_img_to_court)
                sample = jump_filter.update(timestamp_sec, raw_xy, foot_pred)
                hm_engine.update(sample)
                active_elapsed_sec += sample.dt_sec
                last_xy = sample.filtered_xy_m
                last_jump = sample.is_jumping

                box_clr = (0, 165, 255) if sample.is_jumping else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_clr, 2)
                fu, fv = int(round(foot_pred.foot_uv_px[0])), int(round(foot_pred.foot_uv_px[1]))
                cv2.circle(annotated, (fu, fv), 6, (0, 0, 255) if sample.is_jumping else (0, 255, 0), -1)
                tag = "JUMP" if sample.is_jumping else "GROUND"
                cv2.putText(annotated, f"Near Player | {tag}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_clr, 2)

        dashboard = hm_engine.render_side_by_side(
            annotated, last_xy, last_jump, timestamp_sec, not is_main, reason if not is_main else ""
        )

        if args.save_video:
            if writer is None:
                dh, dw = dashboard.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.save_video, fourcc, fps, (dw, dh))
            writer.write(dashboard)

        if not args.headless:
            cv2.imshow("Badminton Realtime Heatmap (Near-Court Player)", dashboard)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if timestamp_sec >= args.duration:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    summary = hm_engine.save_summary(args.output_dir)
    elapsed_wall = max(time.perf_counter() - t_start, 1e-6)
    print(f"Processed {frame_idx} frames in {elapsed_wall:.1f}s ({frame_idx / elapsed_wall:.1f} FPS)")
    print("Summary:", json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Badminton Realtime Heatmap Pipeline (Near-Court Player)")
    parser.add_argument("--config", default="configs/court_config.yaml", help="Path to YAML config")
    parser.add_argument("--video", default=None, help="Path to independent 10-min test video")
    parser.add_argument("--court-mode", choices=["auto", "click"], default="auto")
    parser.add_argument("--corners", default=None, help="Optional JSON file with 4 corners [[x,y],...]")
    parser.add_argument("--weights", default=None, help="Path to trained Stage 2 FootJumpNet (.pt or .onnx)")
    parser.add_argument("--duration", type=float, default=600.0, help="Target stats duration in seconds (default 600s = 10 min)")
    parser.add_argument("--output-dir", default="outputs", help="Directory to save summary outputs")
    parser.add_argument("--save-video", default=None, help="Optional output MP4 path for Side-by-Side video")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run smoke test on reference image")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.synthetic_demo or not args.video:
        res = run_synthetic_demo(config, args.output_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        run_video_pipeline(args, config)


if __name__ == "__main__":
    main()
