"""Realtime Gaussian Heatmap Engine & Side-by-Side Dashboard (TV2).

Accumulates dt_sec-weighted 2D Gaussian dwell density on the standard BWF court
(6.10 m x 13.40 m), applies 98.5th-percentile clipping + TURBO/JET colormap,
computes 6-zone statistics for the near-court half (Front/Mid/Back x Left/Right),
and renders the realtime Side-by-Side dashboard and summary artifacts.
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from src.homography import draw_court_2d
from src.interfaces import CourtPositionSample

ZONE_KEYS = (
    "front_left",
    "front_right",
    "mid_left",
    "mid_right",
    "back_left",
    "back_right",
)


def _resolve_colormap(name_or_id: object) -> int:
    if isinstance(name_or_id, int):
        return name_or_id
    name = str(name_or_id or "turbo").strip().lower()
    if name == "jet":
        return cv2.COLORMAP_JET
    return cv2.COLORMAP_TURBO


class RealtimeHeatmapEngine:
    """Realtime dt-weighted 2D Gaussian heatmap accumulator & renderer."""

    def __init__(self, config: Dict) -> None:
        self.config = config
        court_cfg = config.get("court", {})
        hm_cfg = config.get("heatmap", {})

        self.width_m: float = float(court_cfg.get("width_m", 6.10))
        self.length_m: float = float(court_cfg.get("length_m", 13.40))
        self.net_y_m: float = float(court_cfg.get("net_y_m", 6.70))

        self.scale: int = int(hm_cfg.get("scale_px_per_m", 50))
        self.sigma_m: float = float(hm_cfg.get("gaussian_sigma_m", 0.28))
        self.percentile_clip: float = float(hm_cfg.get("percentile_clip", 98.5))
        self.alpha_blend: float = float(hm_cfg.get("alpha_blend", 0.65))
        self.target_duration_sec: float = float(hm_cfg.get("target_duration_sec", 600.0))
        self.colormap: int = _resolve_colormap(hm_cfg.get("colormap", "turbo"))

        self.base_court: np.ndarray = draw_court_2d(self.scale, config)
        self.h_px, self.w_px = self.base_court.shape[:2]
        self.grid: np.ndarray = np.zeros((self.h_px, self.w_px), dtype=np.float64)

        # Precompute normalized-peak 2D Gaussian patch for O(1) realtime updates
        sigma_px = max(1.0, self.sigma_m * self.scale)
        self._radius: int = max(3, int(math.ceil(3.0 * sigma_px)))
        ax = np.arange(-self._radius, self._radius + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        self._kernel: np.ndarray = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma_px * sigma_px))

        self.total_samples: int = 0
        self.accepted_samples: int = 0
        self.jump_samples: int = 0
        self.active_duration_sec: float = 0.0
        self.total_distance_m: float = 0.0
        self._last_accepted_xy: Optional[Tuple[float, float]] = None
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=40)
        self.zones_sec: Dict[str, float] = {k: 0.0 for k in ZONE_KEYS}

    def _xy_to_px(self, xy_m: Tuple[float, float]) -> Tuple[int, int]:
        x_px = int(round(float(xy_m[0]) * self.scale))
        y_px = int(round(float(xy_m[1]) * self.scale))
        return x_px, y_px

    def _accumulate_zone(self, x_m: float, y_m: float, dt: float) -> None:
        xc = min(max(x_m, 0.0), self.width_m)
        yc = min(max(y_m, self.net_y_m), self.length_m)
        lr = "left" if xc < (self.width_m * 0.5) else "right"
        near_len = max(self.length_m - self.net_y_m, 1e-6)
        rel_y = (yc - self.net_y_m) / near_len
        if rel_y < (1.0 / 3.0):
            fmb = "front"
        elif rel_y < (2.0 / 3.0):
            fmb = "mid"
        else:
            fmb = "back"
        self.zones_sec[f"{fmb}_{lr}"] += dt

    def update(self, sample: CourtPositionSample) -> None:
        """Accumulate a filtered court position sample weighted by dt_sec."""
        self.total_samples += 1
        if sample.is_jumping:
            self.jump_samples += 1
        if not sample.accepted_for_heatmap:
            return

        dt = max(float(sample.dt_sec), 0.0)
        x_m = float(sample.filtered_xy_m[0])
        y_m = float(sample.filtered_xy_m[1])

        self.accepted_samples += 1
        self.active_duration_sec += dt
        if self._last_accepted_xy is not None:
            dx = x_m - self._last_accepted_xy[0]
            dy = y_m - self._last_accepted_xy[1]
            self.total_distance_m += float(math.hypot(dx, dy))
        self._last_accepted_xy = (x_m, y_m)
        self._trail.append((x_m, y_m))

        if dt <= 0.0:
            return

        self._accumulate_zone(x_m, y_m, dt)

        cx, cy = self._xy_to_px((x_m, y_m))
        r = self._radius
        gx0, gx1 = max(0, cx - r), min(self.w_px, cx + r + 1)
        gy0, gy1 = max(0, cy - r), min(self.h_px, cy + r + 1)
        if gx0 >= gx1 or gy0 >= gy1:
            return

        kx0 = gx0 - (cx - r)
        kx1 = kx0 + (gx1 - gx0)
        ky0 = gy0 - (cy - r)
        ky1 = ky0 + (gy1 - gy0)
        self.grid[gy0:gy1, gx0:gx1] += dt * self._kernel[ky0:ky1, kx0:kx1]

    def render_heatmap_2d(
        self,
        current_xy_m: Optional[Tuple[float, float]] = None,
        is_jumping: bool = False,
    ) -> np.ndarray:
        """Render the 2D BWF court overlaid with the accumulated heatmap and current marker."""
        canvas = self.base_court.copy()

        max_val = float(np.max(self.grid))
        if max_val > 1e-9:
            pos = self.grid[self.grid > 1e-9]
            vmax = float(np.percentile(pos, self.percentile_clip)) if pos.size > 0 else max_val
            if vmax <= 1e-9:
                vmax = max_val

            norm = np.clip(self.grid / vmax, 0.0, 1.0)
            heat_u8 = np.rint(norm * 255.0).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(heat_u8, self.colormap)

            # Smooth alpha feathering so low-tail values blend cleanly into the court
            eff_alpha = self.alpha_blend * np.clip((norm - 0.02) / 0.14, 0.0, 1.0)
            blended = (
                canvas.astype(np.float32) * (1.0 - eff_alpha[..., None])
                + heat_bgr.astype(np.float32) * eff_alpha[..., None]
            )
            canvas = np.clip(blended, 0, 255).astype(np.uint8)

        # Draw subtle recent trajectory trail
        if len(self._trail) >= 2:
            pts = []
            for tx_m, ty_m in self._trail:
                px, py = self._xy_to_px((tx_m, ty_m))
                px = int(np.clip(px, 2, self.w_px - 3))
                py = int(np.clip(py, 2, self.h_px - 3))
                pts.append([px, py])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (255, 255, 200), 1, cv2.LINE_AA)

        # Draw current player marker
        if current_xy_m is not None:
            px, py = self._xy_to_px(current_xy_m)
            px = int(np.clip(px, 6, self.w_px - 7))
            py = int(np.clip(py, 6, self.h_px - 7))
            marker_r = max(5, self.scale // 8)
            if is_jumping:
                cv2.circle(canvas, (px, py), marker_r + 3, (0, 140, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), marker_r, (0, 180, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), marker_r + 2, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), marker_r, (0, 255, 255), -1, cv2.LINE_AA)

        return canvas

    def _render_stats_panel(
        self,
        height: int,
        elapsed_sec: float,
        is_jumping: bool,
        is_paused: bool,
        status_text: str,
    ) -> np.ndarray:
        """Render a compact dark sidebar with realtime timer, state, and 6-zone percentages."""
        panel_w = 240
        panel = np.full((height, panel_w, 3), (26, 30, 36), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Header
        cv2.rectangle(panel, (0, 0), (panel_w, 42), (38, 45, 56), -1)
        cv2.putText(panel, "REALTIME HEATMAP", (14, 27), font, 0.60, (240, 245, 250), 2, cv2.LINE_AA)

        # Timer + progress bar
        cur_m, cur_s = int(elapsed_sec // 60), int(elapsed_sec % 60)
        tgt_m, tgt_s = int(self.target_duration_sec // 60), int(self.target_duration_sec % 60)
        cv2.putText(
            panel,
            f"TIME {cur_m:02d}:{cur_s:02d} / {tgt_m:02d}:{tgt_s:02d}",
            (14, 70),
            font,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        progress = min(1.0, max(0.0, elapsed_sec / max(self.target_duration_sec, 1e-6)))
        cv2.rectangle(panel, (14, 82), (panel_w - 14, 92), (60, 66, 75), -1)
        cv2.rectangle(panel, (14, 82), (14 + int(round((panel_w - 28) * progress)), 92), (60, 200, 120), -1)

        # Status badge
        badge_clr = (0, 85, 220) if is_paused else (45, 165, 65)
        badge_lbl = "PAUSED" if is_paused else "LIVE"
        cv2.rectangle(panel, (14, 106), (105, 134), badge_clr, -1)
        cv2.putText(panel, badge_lbl, (24, 126), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        jump_clr = (0, 150, 255) if is_jumping else (80, 200, 120)
        jump_lbl = "JUMP" if is_jumping else "GROUND"
        cv2.rectangle(panel, (116, 106), (panel_w - 14, 134), jump_clr, -1)
        cv2.putText(panel, jump_lbl, (130, 126), font, 0.52, (20, 20, 20), 2, cv2.LINE_AA)

        if status_text:
            cv2.putText(panel, status_text[:28], (14, 154), font, 0.42, (190, 200, 210), 1, cv2.LINE_AA)

        # Summary counters
        stats = self.get_zone_stats()
        y_off = 182
        cv2.line(panel, (14, y_off - 12), (panel_w - 14, y_off - 12), (65, 72, 82), 1)
        cv2.putText(
            panel,
            f"Active: {stats['active_duration_sec']:.1f}s | {stats['total_distance_m']:.1f}m",
            (14, y_off + 6),
            font,
            0.47,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Samples: {stats['accepted_samples']} (Jumps: {stats['jump_samples']})",
            (14, y_off + 28),
            font,
            0.44,
            (175, 185, 195),
            1,
            cv2.LINE_AA,
        )

        # 6-Zone Near-Court breakdown
        y_zone = y_off + 58
        cv2.putText(panel, "NEAR-COURT 6 ZONES", (14, y_zone), font, 0.48, (130, 220, 255), 1, cv2.LINE_AA)
        y_zone += 18
        labels = [
            ("front_left", "Front-L"),
            ("front_right", "Front-R"),
            ("mid_left", "Mid-L"),
            ("mid_right", "Mid-R"),
            ("back_left", "Back-L"),
            ("back_right", "Back-R"),
        ]
        pcts = stats["zones_pct"]
        for key, lbl in labels:
            if y_zone + 28 > height - 10:
                break
            pct = float(pcts[key])
            cv2.putText(panel, f"{lbl:<8} {pct:5.1f}%", (14, y_zone + 12), font, 0.44, (230, 235, 240), 1, cv2.LINE_AA)
            bar_x0, bar_x1 = 122, panel_w - 14
            cv2.rectangle(panel, (bar_x0, y_zone + 2), (bar_x1, y_zone + 12), (55, 62, 72), -1)
            fill_w = int(round((bar_x1 - bar_x0) * min(1.0, pct / 100.0)))
            if fill_w > 0:
                cv2.rectangle(panel, (bar_x0, y_zone + 2), (bar_x0 + fill_w, y_zone + 12), (0, 200, 255), -1)
            y_zone += 28

        return panel

    def render_side_by_side(
        self,
        annotated_frame: np.ndarray,
        current_xy_m: Optional[Tuple[float, float]],
        is_jumping: bool,
        elapsed_sec: float,
        is_paused: bool,
        status_text: str = "",
    ) -> np.ndarray:
        """Render video frame alongside 2D realtime heatmap and 6-zone statistics panel."""
        hm = self.render_heatmap_2d(current_xy_m=current_xy_m, is_jumping=is_jumping)
        target_h = annotated_frame.shape[0]
        new_w = max(1, int(round(hm.shape[1] * (target_h / float(hm.shape[0])))))
        hm_resized = cv2.resize(hm, (new_w, target_h), interpolation=cv2.INTER_AREA)

        stats_panel = self._render_stats_panel(
            height=target_h,
            elapsed_sec=elapsed_sec,
            is_jumping=is_jumping,
            is_paused=is_paused,
            status_text=status_text,
        )

        combined = np.hstack([annotated_frame, hm_resized, stats_panel])
        return combined

    def get_zone_stats(self) -> Dict:
        """Return 6-zone dwell times (sec), percentages, and overall activity metrics."""
        total = self.active_duration_sec
        zones_sec = {k: round(float(self.zones_sec[k]), 3) for k in ZONE_KEYS}
        if total > 1e-9:
            zones_pct = {k: round(100.0 * self.zones_sec[k] / total, 2) for k in ZONE_KEYS}
            dominant = max(ZONE_KEYS, key=lambda k: self.zones_sec[k])
        else:
            zones_pct = {k: 0.0 for k in ZONE_KEYS}
            dominant = "none"

        return {
            "total_samples": self.total_samples,
            "accepted_samples": self.accepted_samples,
            "jump_samples": self.jump_samples,
            "active_duration_sec": round(self.active_duration_sec, 3),
            "total_distance_m": round(self.total_distance_m, 3),
            "zones_sec": zones_sec,
            "zones_pct": zones_pct,
            "dominant_zone": dominant,
        }

    def save_summary(self, output_dir: str) -> Dict:
        """Save heatmap summary image and JSON zone statistics to output_dir."""
        os.makedirs(output_dir, exist_ok=True)
        out_img = os.path.join(output_dir, "heatmap_summary.png")
        stats_path = os.path.join(output_dir, "zone_stats.json")

        hm_bgr = self.render_heatmap_2d(current_xy_m=self._last_accepted_xy, is_jumping=False)
        stats = self.get_zone_stats()

        # Compose crisp summary image with 6-zone breakdown beside the 2D court heatmap
        stats_panel = self._render_stats_panel(
            height=hm_bgr.shape[0],
            elapsed_sec=self.active_duration_sec,
            is_jumping=False,
            is_paused=False,
            status_text="SUMMARY",
        )
        summary_img = np.hstack([hm_bgr, stats_panel])
        cv2.imwrite(out_img, summary_img)

        payload = {"heatmap_image": out_img, "stats_json": stats_path, **stats}
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return payload
