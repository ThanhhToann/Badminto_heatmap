"""Jump parallax correction, speed outlier rejection, and trajectory smoothing (TV5).

Handles elevated-foot Homography parallax errors (z > 0 causes planar projection
to shift backward toward the net/far court) by holding the take-off anchor during
airborne frames (capped by `max_jump_duration_sec`), smoothly blending on landing,
rejecting physically impossible speed spikes (`max_speed_mps`), and applying EMA
smoothing on ground coordinates.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from src.interfaces import CourtPositionSample, FootPrediction


class JumpTrajectoryFilter:
    """Filter 2D court coordinates against jump parallax, outliers, and jitter."""

    def __init__(self, config: Optional[Dict] = None) -> None:
        cfg = (config or {}).get("jump_handler", {})
        self.max_jump_duration_sec: float = float(cfg.get("max_jump_duration_sec", 0.85))
        self.ema_alpha: float = float(cfg.get("ema_alpha", 0.35))
        self.max_speed_mps: float = float(cfg.get("max_speed_mps", 11.0))

        x_range = cfg.get("clamp_x_range_m", [-0.80, 6.90])
        y_range = cfg.get("clamp_y_range_m", [6.40, 14.50])
        self.x_min_m: float = float(x_range[0])
        self.x_max_m: float = float(x_range[1])
        self.y_min_m: float = float(y_range[0])
        self.y_max_m: float = float(y_range[1])

        # Validate bounds and hyperparameters
        if not (0.0 < self.ema_alpha <= 1.0):
            self.ema_alpha = min(max(self.ema_alpha, 0.05), 1.0)
        if self.max_jump_duration_sec <= 0.0:
            self.max_jump_duration_sec = 0.85
        if self.max_speed_mps <= 0.0:
            self.max_speed_mps = 11.0

        self.reset()

    def reset(self) -> None:
        """Reset all internal trajectory, jump, and timing states."""
        self._last_timestamp_sec: Optional[float] = None
        self._last_accepted_timestamp_sec: Optional[float] = None
        self._last_accepted_raw_xy_m: Optional[Tuple[float, float]] = None
        self._filtered_xy_m: Optional[Tuple[float, float]] = None

        self._in_jump: bool = False
        self._jump_start_sec: Optional[float] = None
        self._takeoff_xy_m: Optional[Tuple[float, float]] = None
        self._jump_timed_out: bool = False
        self._landing_blend_steps: int = 0
        self._consecutive_outliers: int = 0
        self._prev_outlier_xy_m: Optional[Tuple[float, float]] = None

        # Diagnostic counters
        self.total_samples: int = 0
        self.jump_events: int = 0
        self.jump_timeouts: int = 0
        self.outlier_rejections: int = 0

    def _clamp_xy(self, x_m: float, y_m: float) -> Tuple[float, float]:
        cx = min(max(x_m, self.x_min_m), self.x_max_m)
        cy = min(max(y_m, self.y_min_m), self.y_max_m)
        return (cx, cy)

    @staticmethod
    def _is_finite_xy(xy: Tuple[float, float]) -> bool:
        return math.isfinite(xy[0]) and math.isfinite(xy[1])

    @staticmethod
    def _distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _ema(self, prev_xy: Tuple[float, float], new_xy: Tuple[float, float], alpha: Optional[float] = None) -> Tuple[float, float]:
        a = self.ema_alpha if alpha is None else alpha
        return (
            a * new_xy[0] + (1.0 - a) * prev_xy[0],
            a * new_xy[1] + (1.0 - a) * prev_xy[1],
        )

    def _exceeds_max_speed(self, candidate_xy: Tuple[float, float], ref_xy: Tuple[float, float], dt_ref_sec: float) -> bool:
        if dt_ref_sec <= 1e-6:
            return False
        dist = self._distance(candidate_xy, ref_xy)
        # Small 0.12m slack absorbs 2-3 px Homography quantization jitter at high FPS
        slack_m = 0.12 if dt_ref_sec < 0.25 else 0.0
        return dist > (self.max_speed_mps * dt_ref_sec + slack_m)

    def update(
        self,
        timestamp_sec: float,
        raw_xy_m: Tuple[float, float],
        foot_pred: FootPrediction,
    ) -> CourtPositionSample:
        """Process a new projected foot coordinate sample and suppress jump parallax."""
        ts = float(timestamp_sec)
        raw_xy = (float(raw_xy_m[0]), float(raw_xy_m[1]))
        self.total_samples += 1

        if self._last_timestamp_sec is None:
            dt_sec = 0.0
        else:
            dt_sec = max(0.0, ts - self._last_timestamp_sec)
        self._last_timestamp_sec = ts

        # Guard non-finite inputs
        if not self._is_finite_xy(raw_xy):
            self.outlier_rejections += 1
            fallback_xy = self._filtered_xy_m or (
                0.5 * (self.x_min_m + self.x_max_m),
                0.5 * (self.y_min_m + self.y_max_m),
            )
            return CourtPositionSample(
                timestamp_sec=ts,
                dt_sec=dt_sec,
                raw_xy_m=raw_xy,
                filtered_xy_m=fallback_xy,
                is_jumping=False,
                accepted_for_heatmap=False,
            )

        clamped_xy = self._clamp_xy(raw_xy[0], raw_xy[1])

        # First valid sample initialization
        if self._filtered_xy_m is None:
            self._filtered_xy_m = clamped_xy
            self._last_accepted_raw_xy_m = clamped_xy
            self._last_accepted_timestamp_sec = ts
            if foot_pred.is_jumping:
                self._in_jump = True
                self._jump_start_sec = ts
                self._takeoff_xy_m = clamped_xy
                self.jump_events += 1
            return CourtPositionSample(
                timestamp_sec=ts,
                dt_sec=dt_sec,
                raw_xy_m=raw_xy,
                filtered_xy_m=self._filtered_xy_m,
                is_jumping=bool(foot_pred.is_jumping),
                accepted_for_heatmap=True,
            )

        just_timed_out = False

        # Case 1: Foot detector reports player is jumping
        if foot_pred.is_jumping:
            if not self._in_jump:
                if not self._jump_timed_out:
                    # Transition GROUND -> JUMP: lock take-off anchor
                    self._in_jump = True
                    self._jump_start_sec = ts
                    self._takeoff_xy_m = self._filtered_xy_m
                    self.jump_events += 1

            if self._in_jump:
                jump_elapsed = ts - (self._jump_start_sec if self._jump_start_sec is not None else ts)
                if jump_elapsed <= self.max_jump_duration_sec:
                    # Hold take-off ground position to eliminate parallax error (z > 0)
                    held_xy = self._takeoff_xy_m or self._filtered_xy_m
                    self._filtered_xy_m = held_xy
                    self._last_accepted_timestamp_sec = ts
                    return CourtPositionSample(
                        timestamp_sec=ts,
                        dt_sec=dt_sec,
                        raw_xy_m=raw_xy,
                        filtered_xy_m=held_xy,
                        is_jumping=True,
                        accepted_for_heatmap=True,
                    )
                else:
                    # Jump exceeded max_jump_duration_sec -> release lock to avoid permanent freeze
                    self._in_jump = False
                    self._jump_timed_out = True
                    self._takeoff_xy_m = None
                    self._jump_start_sec = None
                    just_timed_out = True
                    self.jump_timeouts += 1

        else:
            # Reset timeout latch once detector reports ground again
            self._jump_timed_out = False

            # Transition JUMP -> GROUND: landing interpolation
            if self._in_jump:
                air_dt = max(
                    ts - (self._jump_start_sec if self._jump_start_sec is not None else ts),
                    dt_sec,
                    1e-3,
                )
                self._in_jump = False
                anchor = self._takeoff_xy_m or self._filtered_xy_m

                if self._exceeds_max_speed(clamped_xy, anchor, air_dt):
                    self.outlier_rejections += 1
                    self._filtered_xy_m = anchor
                    return CourtPositionSample(
                        timestamp_sec=ts,
                        dt_sec=dt_sec,
                        raw_xy_m=raw_xy,
                        filtered_xy_m=anchor,
                        is_jumping=False,
                        accepted_for_heatmap=False,
                    )

                # Smoothly interpolate from take-off anchor toward landing position
                landing_alpha = min(0.65, max(self.ema_alpha, 0.50))
                self._filtered_xy_m = self._ema(anchor, clamped_xy, alpha=landing_alpha)
                self._landing_blend_steps = 2
                self._takeoff_xy_m = None
                self._jump_start_sec = None
                self._last_accepted_raw_xy_m = clamped_xy
                self._last_accepted_timestamp_sec = ts
                return CourtPositionSample(
                    timestamp_sec=ts,
                    dt_sec=dt_sec,
                    raw_xy_m=raw_xy,
                    filtered_xy_m=self._filtered_xy_m,
                    is_jumping=False,
                    accepted_for_heatmap=True,
                )

        # Case 2: Normal ground tracking (or post-timeout ground fallback)
        dt_since_accepted = max(
            ts - (self._last_accepted_timestamp_sec if self._last_accepted_timestamp_sec is not None else ts),
            dt_sec,
        )
        speed_ref_xy = self._last_accepted_raw_xy_m or self._filtered_xy_m
        if not just_timed_out and self._exceeds_max_speed(clamped_xy, speed_ref_xy, dt_since_accepted):
            # Check if consecutive samples form a consistent new track (re-acquisition after occlusion)
            if (
                self._prev_outlier_xy_m is not None
                and dt_sec > 1e-6
                and self._distance(clamped_xy, self._prev_outlier_xy_m) <= (self.max_speed_mps * dt_sec + 0.15)
            ):
                self._consecutive_outliers += 1
            else:
                self._consecutive_outliers = 1
            self._prev_outlier_xy_m = clamped_xy

            if self._consecutive_outliers < 5:
                self.outlier_rejections += 1
                return CourtPositionSample(
                    timestamp_sec=ts,
                    dt_sec=dt_sec,
                    raw_xy_m=raw_xy,
                    filtered_xy_m=self._filtered_xy_m,
                    is_jumping=False,
                    accepted_for_heatmap=False,
                )
            # Consistent new trajectory confirmed across 5 frames -> re-anchor smoothly
            self._consecutive_outliers = 0
            self._prev_outlier_xy_m = None
        else:
            self._consecutive_outliers = 0
            self._prev_outlier_xy_m = None

        # Apply EMA smoothing (slightly higher alpha right after landing to finish convergence)
        alpha = self.ema_alpha
        if self._landing_blend_steps > 0:
            alpha = min(0.60, max(self.ema_alpha, 0.45))
            self._landing_blend_steps -= 1

        self._filtered_xy_m = self._ema(self._filtered_xy_m, clamped_xy, alpha=alpha)
        self._last_accepted_raw_xy_m = clamped_xy
        self._last_accepted_timestamp_sec = ts

        return CourtPositionSample(
            timestamp_sec=ts,
            dt_sec=dt_sec,
            raw_xy_m=raw_xy,
            filtered_xy_m=self._filtered_xy_m,
            is_jumping=False,
            accepted_for_heatmap=True,
        )
