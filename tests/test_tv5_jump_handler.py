"""Unit and integration tests for TV5 deliverables.

Covers:
  - src/jump_handler.py (JumpTrajectoryFilter)
  - scripts/evaluate.py (quantitative metrics + tv5_jump_parallax_comparison.png)
  - scripts/export_report_docx.py (Bao_cao_cuoi_ky_khung_Nhom5.docx with embedded figures)
"""

from __future__ import annotations

import math
import os
import unittest
from pathlib import Path

import yaml
from docx import Document

from scripts.evaluate import ZONE_NAMES, run_evaluation
from scripts.export_report_docx import convert_markdown_to_docx
from src.interfaces import FootPrediction
from src.jump_handler import JumpTrajectoryFilter


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_foot_pred(is_jumping: bool = False, jump_prob: float | None = None) -> FootPrediction:
    return FootPrediction(
        foot_uv_px=(512.0, 420.0),
        foot_rel_in_crop=(0.5, 0.95),
        is_jumping=is_jumping,
        jump_prob=(0.92 if is_jumping else 0.05) if jump_prob is None else jump_prob,
        confidence=0.95,
        is_fallback=False,
    )


class TestTV5JumpHandler(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(PROJECT_ROOT / "configs" / "court_config.yaml", "r", encoding="utf-8") as f:
            cls.config = yaml.safe_load(f)

    def test_initial_dt_clamping_and_reset(self) -> None:
        filt = JumpTrajectoryFilter(self.config)
        # First sample outside bounds gets clamped and dt_sec == 0.0
        s0 = filt.update(10.0, (-5.0, 20.0), _make_foot_pred(False))
        self.assertEqual(s0.dt_sec, 0.0)
        self.assertTrue(s0.accepted_for_heatmap)
        self.assertAlmostEqual(s0.filtered_xy_m[0], -0.80, places=5)
        self.assertAlmostEqual(s0.filtered_xy_m[1], 14.50, places=5)

        # Second sample checks dt_sec and non-monotonic guard
        s1 = filt.update(10.25, (3.0, 11.0), _make_foot_pred(False))
        self.assertAlmostEqual(s1.dt_sec, 0.25, places=6)
        s_back = filt.update(10.10, (3.0, 11.0), _make_foot_pred(False))
        self.assertEqual(s_back.dt_sec, 0.0)

        # Reset clears internal state so next update has dt_sec == 0.0
        filt.reset()
        self.assertEqual(filt.total_samples, 0)
        s_reset = filt.update(50.0, (3.05, 10.5), _make_foot_pred(False))
        self.assertEqual(s_reset.dt_sec, 0.0)
        self.assertEqual(s_reset.filtered_xy_m, (3.05, 10.5))

    def test_ema_smoothing_reduces_ground_jitter(self) -> None:
        filt = JumpTrajectoryFilter(self.config)
        filt.update(0.0, (3.00, 10.00), _make_foot_pred(False))
        # Step change of +0.20m in X within speed limit (0.2 / 0.1 = 2.0 m/s <= 11.0)
        s1 = filt.update(0.1, (3.20, 10.00), _make_foot_pred(False))
        expected_x = 0.35 * 3.20 + 0.65 * 3.00
        self.assertAlmostEqual(s1.filtered_xy_m[0], expected_x, places=5)
        self.assertAlmostEqual(s1.filtered_xy_m[1], 10.00, places=5)

    def test_jump_parallax_hold_and_landing_interpolation(self) -> None:
        filt = JumpTrajectoryFilter(self.config)
        # Establish ground position at (3.10, 11.20)
        s_g = filt.update(1.00, (3.10, 11.20), _make_foot_pred(False))
        takeoff_xy = s_g.filtered_xy_m

        # Airborne for 0.45s (< 0.85s) with severe backward parallax shift (-1.6m toward net)
        for step in range(1, 5):
            t = 1.00 + step * 0.10
            s_j = filt.update(t, (3.10, 9.60), _make_foot_pred(True))
            self.assertTrue(s_j.is_jumping)
            self.assertTrue(s_j.accepted_for_heatmap)
            self.assertAlmostEqual(s_j.filtered_xy_m[0], takeoff_xy[0], places=5)
            self.assertAlmostEqual(s_j.filtered_xy_m[1], takeoff_xy[1], places=5)

        # Landing at (3.40, 11.40) -> smoothly interpolated between takeoff (3.10, 11.20) and landing
        s_land = filt.update(1.50, (3.40, 11.40), _make_foot_pred(False))
        self.assertFalse(s_land.is_jumping)
        self.assertTrue(s_land.accepted_for_heatmap)
        self.assertGreater(s_land.filtered_xy_m[0], takeoff_xy[0])
        self.assertLess(s_land.filtered_xy_m[0], 3.40)
        self.assertGreater(s_land.filtered_xy_m[1], takeoff_xy[1])
        self.assertLess(s_land.filtered_xy_m[1], 11.40)

    def test_max_jump_duration_timeout_releases_lock(self) -> None:
        filt = JumpTrajectoryFilter(self.config)
        filt.update(0.0, (3.00, 11.00), _make_foot_pred(False))

        # Jump starts at t=0.50; still within max_jump_duration_sec=0.85 at t=1.00 (0.50s elapsed)
        s_mid = filt.update(0.50, (3.00, 9.50), _make_foot_pred(True))
        self.assertTrue(s_mid.is_jumping)
        self.assertAlmostEqual(s_mid.filtered_xy_m[1], 11.00, places=5)

        s_still = filt.update(1.00, (3.00, 9.50), _make_foot_pred(True))
        self.assertTrue(s_still.is_jumping)

        # At t=1.45 (0.95s elapsed > 0.85s), lock is released
        s_timeout = filt.update(1.45, (3.50, 11.30), _make_foot_pred(True))
        self.assertFalse(s_timeout.is_jumping)
        self.assertEqual(filt.jump_timeouts, 1)
        self.assertGreater(s_timeout.filtered_xy_m[0], 3.00)

    def test_speed_outlier_and_non_finite_rejection(self) -> None:
        filt = JumpTrajectoryFilter(self.config)
        filt.update(0.0, (3.00, 10.00), _make_foot_pred(False))

        # Teleport 4.0m in 0.05s (80 m/s >> 11.0 m/s)
        s_out = filt.update(0.05, (3.00, 6.50), _make_foot_pred(False))
        self.assertFalse(s_out.accepted_for_heatmap)
        self.assertEqual(s_out.filtered_xy_m, (3.00, 10.00))

        # Non-finite coordinate rejected safely
        s_nan = filt.update(0.10, (math.nan, 10.0), _make_foot_pred(False))
        self.assertFalse(s_nan.accepted_for_heatmap)
        self.assertEqual(s_nan.filtered_xy_m, (3.00, 10.00))

        # Subsequent normal sample recovers smoothly
        s_ok = filt.update(0.15, (3.10, 10.05), _make_foot_pred(False))
        self.assertTrue(s_ok.accepted_for_heatmap)
        self.assertGreater(s_ok.filtered_xy_m[0], 3.00)

    def test_evaluate_script_outputs_and_improvements(self) -> None:
        out_dir = PROJECT_ROOT / "outputs"
        metrics = run_evaluation(
            config_path=str(PROJECT_ROOT / "configs" / "court_config.yaml"),
            output_dir=str(out_dir),
            duration_sec=600.0,
            fps=30.0,
            seed=42,
        )
        png_path = out_dir / "tv5_jump_parallax_comparison.png"
        json_path = out_dir / "tv5_eval_metrics.json"
        self.assertTrue(png_path.exists())
        self.assertGreater(png_path.stat().st_size, 10_000)
        self.assertTrue(json_path.exists())

        # Filtered trajectory must significantly beat raw Homography overall & during jumps
        self.assertLess(metrics["overall"]["filtered_rmse_cm"], metrics["overall"]["raw_rmse_cm"])
        self.assertLess(metrics["jump_phase"]["filtered_rmse_cm"], metrics["jump_phase"]["raw_rmse_cm"])
        self.assertGreater(metrics["performance"]["filter_fps"], 30.0)

        total_pct = sum(metrics["zone_distribution_pct"][z] for z in ZONE_NAMES)
        self.assertAlmostEqual(total_pct, 100.0, delta=0.2)

    def test_export_report_docx_embeds_figures(self) -> None:
        md_path = PROJECT_ROOT / "docs" / "BAO_CAO_CUOI_KY_DRAFT.md"
        out_docx = PROJECT_ROOT / "outputs" / "Bao_cao_cuoi_ky_khung_Nhom5.docx"
        self.assertTrue(md_path.exists(), "Missing docs/BAO_CAO_CUOI_KY_DRAFT.md")

        # Ensure comparison image exists before exporting report
        comp_png = PROJECT_ROOT / "outputs" / "tv5_jump_parallax_comparison.png"
        if not comp_png.exists():
            run_evaluation(
                config_path=str(PROJECT_ROOT / "configs" / "court_config.yaml"),
                output_dir=str(PROJECT_ROOT / "outputs"),
            )

        out_path, embedded = convert_markdown_to_docx(md_path, out_docx)
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 20_000)

        embedded_names = {Path(p).name for p in embedded}
        self.assertIn("flowchart_pipeline.png", embedded_names)
        self.assertIn("tv5_jump_parallax_comparison.png", embedded_names)

        doc = Document(str(out_path))
        self.assertGreaterEqual(len(doc.tables), 2)
        self.assertGreaterEqual(len(doc.inline_shapes), 2)


if __name__ == "__main__":
    unittest.main()
