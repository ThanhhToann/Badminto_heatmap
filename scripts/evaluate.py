"""Quantitative evaluation & visualization for JumpTrajectoryFilter (TV5).

Evaluates:
  1. Coordinate projection error (cm & equivalent pixels) before vs. after JumpTrajectoryFilter
  2. Jump classification metrics (Accuracy, Precision, Recall, F1)
  3. Processing speed (FPS) against realtime 30 FPS requirement
  4. 10-minute (600s) 6-zone near-court activity distribution

Generates:
  - outputs/tv5_jump_parallax_comparison.png
  - outputs/tv5_eval_metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import yaml

# Ensure project root is importable when executed as `python scripts/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.interfaces import FootPrediction
from src.jump_handler import JumpTrajectoryFilter


ZONE_NAMES = [
    "Front-Left",
    "Front-Center",
    "Front-Right",
    "Back-Left",
    "Back-Center",
    "Back-Right",
]


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_reference_homography(config: Dict) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Build planar Homography from reference image geometry (1024x575 fallback if needed)."""
    ref_path = PROJECT_ROOT / config["scope"]["reference_image"]
    img = None
    if ref_path.exists():
        raw_bytes = np.fromfile(str(ref_path), dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img is not None:
        h, w = img.shape[:2]
    else:
        h, w = 575, 1024

    # Broadcast rear camera approximate outer court corners on 1024x575 reference image
    corners_px = np.array(
        [
            [w * 0.242, h * 0.391],  # TL (0.0, 0.0)
            [w * 0.758, h * 0.391],  # TR (6.10, 0.0)
            [w * 0.908, h * 0.948],  # BR (6.10, 13.40)
            [w * 0.092, h * 0.948],  # BL (0.0, 13.40)
        ],
        dtype=np.float32,
    )
    cw = float(config["court"]["width_m"])
    cl = float(config["court"]["length_m"])
    dst_m = np.array([[0.0, 0.0], [cw, 0.0], [cw, cl], [0.0, cl]], dtype=np.float32)

    H_img_to_court = cv2.getPerspectiveTransform(corners_px, dst_m)
    H_court_to_img = cv2.getPerspectiveTransform(dst_m, corners_px)
    return H_img_to_court, H_court_to_img, (w, h)


def project_court_to_px(xy_m: Tuple[float, float], H_court_to_img: np.ndarray) -> Tuple[float, float]:
    pt = np.array([[[float(xy_m[0]), float(xy_m[1])]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H_court_to_img)[0, 0]
    return float(out[0]), float(out[1])


def project_px_to_court(uv_px: Tuple[float, float], H_img_to_court: np.ndarray) -> Tuple[float, float]:
    pt = np.array([[[float(uv_px[0]), float(uv_px[1])]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H_img_to_court)[0, 0]
    return float(out[0]), float(out[1])


def classify_near_court_zone(x_m: float, y_m: float, config: Dict) -> str:
    """Assign a near-court coordinate (X_m, Y_m) into one of 6 tactical zones."""
    cw = float(config["court"]["width_m"])
    net_y = float(config["court"]["net_y_m"])
    cl = float(config["court"]["length_m"])
    mid_y = 0.5 * (net_y + cl)  # 10.05 m

    col_w = cw / 3.0
    if x_m < col_w:
        col_name = "Left"
    elif x_m < 2.0 * col_w:
        col_name = "Center"
    else:
        col_name = "Right"

    row_name = "Front" if y_m < mid_y else "Back"
    return f"{row_name}-{col_name}"


def simulate_10min_trajectory(
    config: Dict,
    H_img_to_court: np.ndarray,
    H_court_to_img: np.ndarray,
    duration_sec: float = 600.0,
    fps: float = 30.0,
    seed: int = 42,
) -> Dict:
    """Simulate realistic 10-min near-court singles match with jump parallax & noise."""
    rng = np.random.default_rng(seed)
    n_frames = int(round(duration_sec * fps))
    dt = 1.0 / fps

    # Camera 3D position in court coordinate system (rear elevated broadcast camera)
    cam_x, cam_y, cam_z = 3.05, 22.5, 6.8

    # Generate smooth rally waypoints across the 6 near-court zones
    zone_centers = [
        (1.25, 8.20),   # Front-Left
        (3.05, 8.10),   # Front-Center
        (4.85, 8.20),   # Front-Right
        (1.15, 11.90),  # Back-Left
        (3.05, 11.40),  # Back-Center
        (4.95, 11.90),  # Back-Right
    ]
    # Tactical rally weights (singles players spend more time near center/back)
    zone_probs = np.array([0.14, 0.14, 0.14, 0.18, 0.22, 0.18])

    timestamps = np.arange(n_frames, dtype=np.float64) * dt
    gt_xy = np.zeros((n_frames, 2), dtype=np.float64)
    gt_z = np.zeros(n_frames, dtype=np.float64)
    gt_jump = np.zeros(n_frames, dtype=bool)

    # Smooth piecewise-cosine trajectory between rally shots (~1.2s per shot)
    cur_pos = np.array([3.05, 10.60], dtype=np.float64)
    idx = 0
    while idx < n_frames:
        shot_dur_frames = int(rng.integers(int(0.8 * fps), int(1.8 * fps)))
        next_zone = zone_centers[int(rng.choice(len(zone_centers), p=zone_probs))]
        target = np.array(
            [
                next_zone[0] + rng.normal(0.0, 0.25),
                next_zone[1] + rng.normal(0.0, 0.25),
            ],
            dtype=np.float64,
        )
        target[0] = np.clip(target[0], 0.35, 5.75)
        target[1] = np.clip(target[1], 7.10, 13.05)

        end_idx = min(n_frames, idx + shot_dur_frames)
        span = max(end_idx - idx, 1)

        # Inject realistic jump smash / clear near end of approach (~24% of back/mid-court shots)
        do_jump = target[1] > 9.4 and rng.random() < 0.24 and span >= int(0.7 * fps)
        if do_jump:
            jump_len = int(rng.integers(int(0.35 * fps), int(0.58 * fps)))
            approach_len = max(2, span - jump_len)
            alpha_app = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, approach_len)))
            land_target = np.array(
                [
                    np.clip(target[0] + rng.uniform(-0.20, 0.20), 0.35, 5.75),
                    np.clip(target[1] + rng.uniform(-0.20, 0.25), 7.10, 13.05),
                ],
                dtype=np.float64,
            )
            gt_xy[idx : idx + approach_len, 0] = cur_pos[0] + (target[0] - cur_pos[0]) * alpha_app
            gt_xy[idx : idx + approach_len, 1] = cur_pos[1] + (target[1] - cur_pos[1]) * alpha_app

            j_start = idx + approach_len
            j_end = end_idx
            air_t = np.linspace(0.0, 1.0, j_end - j_start)
            gt_xy[j_start:j_end, 0] = target[0] + (land_target[0] - target[0]) * air_t
            gt_xy[j_start:j_end, 1] = target[1] + (land_target[1] - target[1]) * air_t

            peak_z = rng.uniform(0.48, 0.75)  # 48-75 cm vertical jump height
            gt_z[j_start:j_end] = peak_z * np.sin(np.pi * air_t)
            gt_jump[j_start:j_end] = True
            cur_pos = land_target
        else:
            alpha_curve = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, span)))
            gt_xy[idx:end_idx, 0] = cur_pos[0] + (target[0] - cur_pos[0]) * alpha_curve
            gt_xy[idx:end_idx, 1] = cur_pos[1] + (target[1] - cur_pos[1]) * alpha_curve
            cur_pos = target

        idx = end_idx

    # Simulate physical camera parallax + pixel localization noise + Stage 2 predictions + outliers
    raw_xy = np.zeros((n_frames, 2), dtype=np.float64)
    raw_uv = np.zeros((n_frames, 2), dtype=np.float64)
    gt_uv = np.zeros((n_frames, 2), dtype=np.float64)
    pred_jump = gt_jump.copy()

    # Realistic Stage 2 jump classifier behavior: slight boundary uncertainty + rare 0.4% flicker
    pred_jump = gt_jump.copy()
    for k in range(1, n_frames - 1):
        if gt_jump[k] and not gt_jump[k - 1] and rng.random() < 0.35:
            pred_jump[k] = False  # 1-frame takeoff detection lag
        if gt_jump[k] and not gt_jump[k + 1] and rng.random() < 0.30:
            pred_jump[k] = False  # 1-frame early landing
    flicker_mask = rng.random(n_frames) < 0.004
    pred_jump = np.logical_xor(pred_jump, flicker_mask)

    # ~0.4% speed outliers (Stage 1/2 momentary mis-detection spike)
    outlier_mask = rng.random(n_frames) < 0.004

    for i in range(n_frames):
        gx, gy = gt_xy[i]
        gz = gt_z[i]
        gt_uv[i] = project_court_to_px((gx, gy), H_court_to_img)

        # Ray intersection from camera (cam_x, cam_y, cam_z) through elevated foot (gx, gy, gz) onto Z=0
        if gz > 0.0:
            scale = gz / max(cam_z - gz, 0.5)
            px_m = gx + scale * (gx - cam_x)
            py_m = gy + scale * (gy - cam_y)
        else:
            px_m, py_m = gx, gy

        # Project to pixels, add Stage 2 foot localization noise (~2.5 px), project back via Homography
        u, v = project_court_to_px((px_m, py_m), H_court_to_img)
        u_noisy = u + rng.normal(0.0, 2.5)
        v_noisy = v + rng.normal(0.0, 2.2)

        if outlier_mask[i]:
            u_noisy += rng.choice([-1.0, 1.0]) * rng.uniform(95.0, 160.0)
            v_noisy -= rng.uniform(70.0, 130.0)

        raw_uv[i] = (u_noisy, v_noisy)
        raw_xy[i] = project_px_to_court((u_noisy, v_noisy), H_img_to_court)

    return {
        "timestamps": timestamps,
        "gt_xy": gt_xy,
        "gt_uv": gt_uv,
        "gt_z": gt_z,
        "gt_jump": gt_jump,
        "pred_jump": pred_jump,
        "raw_xy": raw_xy,
        "raw_uv": raw_uv,
        "outlier_mask": outlier_mask,
    }


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum(np.logical_and(y_true, y_pred)))
    fp = int(np.sum(np.logical_and(~y_true, y_pred)))
    fn = int(np.sum(np.logical_and(y_true, ~y_pred)))
    tn = int(np.sum(np.logical_and(~y_true, ~y_pred)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def plot_comparison(
    sim: Dict,
    filtered_xy: np.ndarray,
    metrics: Dict,
    config: Dict,
    out_png: Path,
) -> None:
    """Create 3-panel evaluation chart saved to outputs/tv5_jump_parallax_comparison.png."""
    timestamps = sim["timestamps"]
    gt_xy = sim["gt_xy"]
    raw_xy = sim["raw_xy"]
    gt_jump = sim["gt_jump"]

    # Pick a clean 30-second window containing at least 2 jump events for visual clarity
    fps = 30
    win_len = 30 * fps
    best_start = 0
    best_jumps = -1
    for s in range(0, max(1, len(timestamps) - win_len), 5 * fps):
        c = int(np.sum(gt_jump[s : s + win_len]))
        if c > best_jumps:
            best_jumps = c
            best_start = s
    w0, w1 = best_start, min(len(timestamps), best_start + win_len)

    t_win = timestamps[w0:w1] - timestamps[w0]
    gt_win = gt_xy[w0:w1]
    raw_win = raw_xy[w0:w1]
    flt_win = filtered_xy[w0:w1]
    jmp_win = gt_jump[w0:w1]

    raw_err_cm = np.linalg.norm(raw_win - gt_win, axis=1) * 100.0
    flt_err_cm = np.linalg.norm(flt_win - gt_win, axis=1) * 100.0

    fig = plt.figure(figsize=(14, 8), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1.0, 1.0], wspace=0.26, hspace=0.34)

    # Panel A: 2D Near-court Trajectory (Bird's-eye view)
    ax_court = fig.add_subplot(gs[:, 0])
    ax_court.set_facecolor("#2d6e37")
    cw = float(config["court"]["width_m"])
    cl = float(config["court"]["length_m"])
    net_y = float(config["court"]["net_y_m"])
    singles_m = float(config["court"]["singles_margin_m"])
    short_srv = float(config["court"]["short_service_offset_m"])
    long_srv_d = float(config["court"]["long_service_doubles_offset_m"])

    # Court lines for near-court half
    ax_court.add_patch(patches.Rectangle((0.0, net_y), cw, cl - net_y, fill=False, edgecolor="white", linewidth=2.0))
    ax_court.plot([singles_m, singles_m], [net_y, cl], color="white", linewidth=1.2)
    ax_court.plot([cw - singles_m, cw - singles_m], [net_y, cl], color="white", linewidth=1.2)
    ax_court.plot([0.0, cw], [net_y + short_srv, net_y + short_srv], color="white", linewidth=1.2)
    ax_court.plot([0.0, cw], [cl - long_srv_d, cl - long_srv_d], color="white", linewidth=1.2)
    ax_court.plot([cw / 2.0, cw / 2.0], [net_y + short_srv, cl], color="white", linewidth=1.2)
    ax_court.axhline(net_y, color="#ffd166", linewidth=2.8, label="Lưới (Net Y=6.70m)")

    # Clip raw display outliers slightly for clean court readability
    raw_disp_x = np.clip(raw_win[:, 0], -0.6, cw + 0.6)
    raw_disp_y = np.clip(raw_win[:, 1], 5.3, cl + 0.6)
    ax_court.plot(raw_disp_x, raw_disp_y, color="#ff6b6b", alpha=0.65, linewidth=1.1, label="Raw Homography (lỗi thị sai)")
    ax_court.plot(gt_win[:, 0], gt_win[:, 1], color="#111827", linestyle="--", linewidth=1.8, label="Ground Truth")
    ax_court.plot(flt_win[:, 0], flt_win[:, 1], color="#00d4ff", linewidth=2.0, label="JumpTrajectoryFilter (TV5)")

    ax_court.set_xlim(-0.7, cw + 0.7)
    ax_court.set_ylim(cl + 0.7, 5.2)  # Inverted Y: net at top, baseline at bottom (matches broadcast view)
    ax_court.set_xlabel("Trục ngang sân X (m)", fontsize=10, fontweight="bold")
    ax_court.set_ylabel("Trục dọc sân Y (m) — Hướng về phía lưới ↑", fontsize=10, fontweight="bold")
    ax_court.set_title("A. Quỹ đạo VĐV nửa sân gần (trích đoạn 30s)", fontsize=11.5, fontweight="bold")
    ax_court.legend(loc="lower right", fontsize=8.2, framealpha=0.9)
    ax_court.grid(color="white", alpha=0.15, linestyle=":")

    # Panel B: Coordinate Error over Time (cm)
    ax_err = fig.add_subplot(gs[0, 1])
    ax_err.plot(t_win, np.clip(raw_err_cm, 0, 260), color="#e63946", alpha=0.75, linewidth=1.2, label="Trước lọc (Raw Homography)")
    ax_err.plot(t_win, flt_err_cm, color="#1d3557", linewidth=1.8, label="Sau lọc (JumpTrajectoryFilter)")

    # Shade jump intervals
    in_seg = False
    seg_start = 0.0
    labeled_jump = False
    for k in range(len(t_win)):
        if jmp_win[k] and not in_seg:
            in_seg = True
            seg_start = t_win[k]
        elif not jmp_win[k] and in_seg:
            in_seg = False
            ax_err.axvspan(
                seg_start,
                t_win[k],
                color="#ffb703",
                alpha=0.28,
                label="Pha nhảy (z > 0)" if not labeled_jump else None,
            )
            labeled_jump = True
    if in_seg:
        ax_err.axvspan(seg_start, t_win[-1], color="#ffb703", alpha=0.28)

    ax_err.set_xlabel("Thời gian trích đoạn (giây)", fontsize=10, fontweight="bold")
    ax_err.set_ylabel("Sai số vị trí (cm)", fontsize=10, fontweight="bold")
    ax_err.set_title("B. So sánh sai số vị trí theo thời gian (Triệt tiêu gai thị sai khi nhảy)", fontsize=11.5, fontweight="bold")
    ax_err.legend(loc="upper right", fontsize=8.5)
    ax_err.grid(alpha=0.3, linestyle="--")

    # Panel C: 6-Zone 10-Min Distribution + Summary Metrics Box
    ax_zone = fig.add_subplot(gs[1, 1])
    zone_pcts = [metrics["zone_distribution_pct"][z] for z in ZONE_NAMES]
    colors = ["#4ea8de", "#48bfe3", "#56cfe1", "#4361ee", "#3a0ca3", "#7209b7"]
    bars = ax_zone.bar(ZONE_NAMES, zone_pcts, color=colors, edgecolor="#1d3557", linewidth=0.8)
    for bar, pct in zip(bars, zone_pcts):
        ax_zone.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.6,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_zone.set_ylim(0, max(zone_pcts) + 13.5)
    ax_zone.set_ylabel("Thời gian hoạt động (%)", fontsize=10, fontweight="bold")
    ax_zone.set_title("C. Phân bố 6 vùng sân gần (600s = 10 phút) & Chỉ số định lượng", fontsize=11.5, fontweight="bold")
    ax_zone.tick_params(axis="x", labelsize=8.5)
    ax_zone.grid(axis="y", alpha=0.3, linestyle="--")

    summary_txt = (
        f"RMSE toàn trận: {metrics['overall']['raw_rmse_cm']:.1f} cm → {metrics['overall']['filtered_rmse_cm']:.1f} cm "
        f"(-{metrics['overall']['rmse_reduction_pct']:.1f}%)\n"
        f"RMSE khi nhảy: {metrics['jump_phase']['raw_rmse_cm']:.1f} cm → {metrics['jump_phase']['filtered_rmse_cm']:.1f} cm "
        f"(-{metrics['jump_phase']['rmse_reduction_pct']:.1f}%)\n"
        f"Jump Cls Acc: {metrics['jump_classification']['accuracy']*100:.1f}% | "
        f"Filter Speed: {metrics['performance']['filter_fps']:.0f} FPS"
    )
    ax_zone.text(
        0.98,
        0.95,
        summary_txt,
        transform=ax_zone.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.95),
    )

    fig.suptitle(
        "ĐÁNH GIÁ HIỆU NĂNG BỘ LỌC QUỸ ĐẠO & KHỬ THỊ SAI NHẢY (TV5 — NHÓM 5)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    config_path: str = "configs/court_config.yaml",
    output_dir: str = "outputs",
    duration_sec: float = 600.0,
    fps: float = 30.0,
    seed: int = 42,
) -> Dict:
    """Execute quantitative evaluation and save comparison plot + JSON report."""
    config = load_config(config_path)
    H_img_to_court, H_court_to_img, ref_size = build_reference_homography(config)
    sim = simulate_10min_trajectory(
        config,
        H_img_to_court,
        H_court_to_img,
        duration_sec=duration_sec,
        fps=fps,
        seed=seed,
    )

    n_frames = len(sim["timestamps"])
    filtered_xy = np.zeros((n_frames, 2), dtype=np.float64)
    eff_jump = np.zeros(n_frames, dtype=bool)
    accepted_mask = np.zeros(n_frames, dtype=bool)
    dt_arr = np.zeros(n_frames, dtype=np.float64)

    filt = JumpTrajectoryFilter(config)
    t_start = time.perf_counter()
    for i in range(n_frames):
        fp = FootPrediction(
            foot_uv_px=(float(sim["raw_uv"][i, 0]), float(sim["raw_uv"][i, 1])),
            foot_rel_in_crop=(0.5, 0.95),
            is_jumping=bool(sim["pred_jump"][i]),
            jump_prob=0.90 if sim["pred_jump"][i] else 0.08,
            confidence=0.92,
            is_fallback=False,
        )
        sample = filt.update(float(sim["timestamps"][i]), (float(sim["raw_xy"][i, 0]), float(sim["raw_xy"][i, 1])), fp)
        filtered_xy[i] = sample.filtered_xy_m
        eff_jump[i] = sample.is_jumping
        accepted_mask[i] = sample.accepted_for_heatmap
        dt_arr[i] = sample.dt_sec
    elapsed_sec = max(time.perf_counter() - t_start, 1e-9)

    # Coordinate errors (cm & px)
    raw_err_m = np.linalg.norm(sim["raw_xy"] - sim["gt_xy"], axis=1)
    flt_err_m = np.linalg.norm(filtered_xy - sim["gt_xy"], axis=1)

    flt_uv = np.array([project_court_to_px((float(x), float(y)), H_court_to_img) for x, y in filtered_xy])
    raw_err_px = np.linalg.norm(sim["raw_uv"] - sim["gt_uv"], axis=1)
    flt_err_px = np.linalg.norm(flt_uv - sim["gt_uv"], axis=1)

    def summarize_errors(mask: np.ndarray) -> Dict[str, float]:
        r_m = raw_err_m[mask]
        f_m = flt_err_m[mask]
        r_px = raw_err_px[mask]
        f_px = flt_err_px[mask]
        raw_rmse_cm = float(np.sqrt(np.mean(r_m**2)) * 100.0)
        flt_rmse_cm = float(np.sqrt(np.mean(f_m**2)) * 100.0)
        red = (raw_rmse_cm - flt_rmse_cm) / max(raw_rmse_cm, 1e-9) * 100.0
        return {
            "sample_count": int(np.sum(mask)),
            "raw_rmse_cm": round(raw_rmse_cm, 2),
            "filtered_rmse_cm": round(flt_rmse_cm, 2),
            "rmse_reduction_pct": round(red, 2),
            "raw_mae_cm": round(float(np.mean(r_m) * 100.0), 2),
            "filtered_mae_cm": round(float(np.mean(f_m) * 100.0), 2),
            "raw_max_cm": round(float(np.max(r_m) * 100.0), 2),
            "filtered_max_cm": round(float(np.max(f_m) * 100.0), 2),
            "raw_rmse_px": round(float(np.sqrt(np.mean(r_px**2))), 2),
            "filtered_rmse_px": round(float(np.sqrt(np.mean(f_px**2))), 2),
        }

    all_mask = np.ones(n_frames, dtype=bool)
    jump_mask = sim["gt_jump"]
    ground_mask = ~sim["gt_jump"]

    # 6-zone near-court stats weighted by dt_sec
    zone_time = {z: 0.0 for z in ZONE_NAMES}
    total_time = 0.0
    for i in range(n_frames):
        if not accepted_mask[i]:
            continue
        w_dt = dt_arr[i] if dt_arr[i] > 0.0 else (1.0 / fps)
        z_name = classify_near_court_zone(float(filtered_xy[i, 0]), float(filtered_xy[i, 1]), config)
        zone_time[z_name] += w_dt
        total_time += w_dt

    zone_pct = {
        z: round(zone_time[z] / max(total_time, 1e-9) * 100.0, 2)
        for z in ZONE_NAMES
    }

    metrics = {
        "duration_sec": duration_sec,
        "frames_evaluated": n_frames,
        "reference_resolution": f"{ref_size[0]}x{ref_size[1]}",
        "overall": summarize_errors(all_mask),
        "jump_phase": summarize_errors(jump_mask),
        "ground_phase": summarize_errors(ground_mask),
        "jump_classification": compute_binary_metrics(sim["gt_jump"], sim["pred_jump"]),
        "filter_diagnostics": {
            "jump_events": filt.jump_events,
            "jump_timeouts": filt.jump_timeouts,
            "outlier_rejections": filt.outlier_rejections,
            "accepted_samples": int(np.sum(accepted_mask)),
        },
        "performance": {
            "filter_elapsed_sec": round(elapsed_sec, 4),
            "filter_fps": round(n_frames / elapsed_sec, 1),
            "realtime_target_fps": fps,
        },
        "zone_distribution_sec": {z: round(zone_time[z], 2) for z in ZONE_NAMES},
        "zone_distribution_pct": zone_pct,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "tv5_jump_parallax_comparison.png"
    out_json = out_dir / "tv5_eval_metrics.json"

    plot_comparison(sim, filtered_xy, metrics, config, out_png)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TV5 JumpTrajectoryFilter and generate comparison charts.")
    parser.add_argument("--config", default="configs/court_config.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", default="outputs", help="Directory for evaluation artifacts")
    parser.add_argument("--duration", type=float, default=600.0, help="Evaluation duration in seconds (default 600s)")
    parser.add_argument("--fps", type=float, default=30.0, help="Simulated frame rate (default 30 FPS)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_evaluation(
        config_path=args.config,
        output_dir=args.output_dir,
        duration_sec=args.duration,
        fps=args.fps,
        seed=args.seed,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
