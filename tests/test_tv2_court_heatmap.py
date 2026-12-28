"""Unit & visual verification tests for TV2: homography, court_detector, heatmap_engine."""

from __future__ import annotations

import math
import os
import tempfile
import unittest

import cv2
import numpy as np
import yaml

from src.court_detector import calibrate_court, detect_court_corners_auto
from src.heatmap_engine import ZONE_KEYS, RealtimeHeatmapEngine
from src.homography import (
    build_calibration_from_corners,
    draw_court_2d,
    project_court_to_image,
    project_point_to_court,
)
from src.interfaces import CourtCalibration, CourtPositionSample


class TestTV2CourtAndHeatmap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open("configs/court_config.yaml", "r", encoding="utf-8") as f:
            cls.config = yaml.safe_load(f)
        cls.ref_img = cv2.imread("assets/reference_camera_angle.jpg")
        assert cls.ref_img is not None, "Missing assets/reference_camera_angle.jpg"
        os.makedirs("outputs", exist_ok=True)

    def test_homography_round_trip_and_draw_court_2d(self) -> None:
        corners = np.array(
            [[276.0, 245.0], [736.0, 245.0], [858.0, 533.0], [175.0, 533.0]],
            dtype=np.float32,
        )
        calib = build_calibration_from_corners(corners, self.config, method="auto")
        self.assertIsInstance(calib, CourtCalibration)
        self.assertEqual(calib.corners_px.shape, (4, 2))
        self.assertEqual(calib.homography_img_to_court.shape, (3, 3))
        self.assertEqual(calib.homography_court_to_img.shape, (3, 3))
        self.assertEqual(calib.near_court_roi_px.shape, (4, 2))

        cw = float(self.config["court"]["width_m"])
        cl = float(self.config["court"]["length_m"])
        expected_court = [(0.0, 0.0), (cw, 0.0), (cw, cl), (0.0, cl)]
        for uv, xy_exp in zip(corners, expected_court):
            xy = project_point_to_court((float(uv[0]), float(uv[1])), calib.homography_img_to_court)
            self.assertAlmostEqual(xy[0], xy_exp[0], places=3)
            self.assertAlmostEqual(xy[1], xy_exp[1], places=3)

            uv_back = project_court_to_image(xy, calib.homography_court_to_img)
            self.assertAlmostEqual(uv_back[0], float(uv[0]), places=2)
            self.assertAlmostEqual(uv_back[1], float(uv[1]), places=2)

        # Check 2D court drawing (6.1m x 13.4m at scale=50 -> 305 x 670)
        court2d = draw_court_2d(scale_px_per_m=50, config=self.config)
        self.assertEqual(court2d.shape, (670, 305, 3))
        self.assertEqual(court2d.dtype, np.uint8)
        # Near half (Y in [6.7, 13.4]) should be brighter green than far half
        far_mean = float(np.mean(court2d[:330, :, 1]))
        near_mean = float(np.mean(court2d[340:, :, 1]))
        self.assertGreater(near_mean, far_mean)

    def test_auto_court_detector_on_reference_image(self) -> None:
        corners = detect_court_corners_auto(self.ref_img, self.config)
        self.assertEqual(corners.shape, (4, 2))
        self.assertEqual(corners.dtype, np.float32)

        tl, tr, br, bl = corners
        # Clockwise trapezoid invariants for rear broadcast view
        self.assertLess(tl[0], tr[0])
        self.assertLess(bl[0], br[0])
        self.assertLess(tl[1], bl[1])
        self.assertLess(tr[1], br[1])
        self.assertLess(tr[0] - tl[0], br[0] - bl[0])

        # Verify detected corners align closely with reference image outer court lines
        self.assertAlmostEqual(float(tl[0]), 276.0, delta=12.0)
        self.assertAlmostEqual(float(tl[1]), 245.0, delta=8.0)
        self.assertAlmostEqual(float(tr[0]), 736.0, delta=12.0)
        self.assertAlmostEqual(float(tr[1]), 245.0, delta=8.0)
        self.assertAlmostEqual(float(br[0]), 858.0, delta=12.0)
        self.assertAlmostEqual(float(br[1]), 533.5, delta=8.0)
        self.assertAlmostEqual(float(bl[0]), 174.5, delta=12.0)
        self.assertAlmostEqual(float(bl[1]), 533.5, delta=8.0)

        calib_auto = calibrate_court(self.ref_img, self.config, mode="auto")
        self.assertEqual(calib_auto.method, "auto")

        calib_manual = calibrate_court(self.ref_img, self.config, mode="click", manual_corners=corners)
        self.assertEqual(calib_manual.method, "click")

        # Save calibration preview image for visual verification
        vis = self.ref_img.copy()
        cv2.polylines(vis, [calib_auto.near_court_roi_px], True, (255, 200, 0), 2, cv2.LINE_AA)
        cv2.polylines(vis, [calib_auto.corners_px.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)

        cw = float(self.config["court"]["width_m"])
        cl = float(self.config["court"]["length_m"])
        net_y = float(self.config["court"]["net_y_m"])
        short_off = float(self.config["court"]["short_service_offset_m"])
        long_off = float(self.config["court"]["long_service_doubles_offset_m"])
        sm = float(self.config["court"]["singles_margin_m"])

        # Project BWF interior court lines onto the image
        bwf_segments = [
            ((0.0, long_off), (cw, long_off), (0, 255, 255)),
            ((0.0, net_y - short_off), (cw, net_y - short_off), (0, 255, 255)),
            ((0.0, net_y), (cw, net_y), (0, 140, 255)),
            ((0.0, net_y + short_off), (cw, net_y + short_off), (0, 255, 255)),
            ((0.0, cl - long_off), (cw, cl - long_off), (0, 255, 255)),
            ((sm, 0.0), (sm, cl), (255, 255, 0)),
            ((cw - sm, 0.0), (cw - sm, cl), (255, 255, 0)),
            ((cw * 0.5, 0.0), (cw * 0.5, net_y - short_off), (255, 255, 0)),
            ((cw * 0.5, net_y + short_off), (cw * 0.5, cl), (255, 255, 0)),
        ]
        for p0_m, p1_m, color in bwf_segments:
            u0, v0 = project_court_to_image(p0_m, calib_auto.homography_court_to_img)
            u1, v1 = project_court_to_image(p1_m, calib_auto.homography_court_to_img)
            cv2.line(vis, (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1))), color, 1, cv2.LINE_AA)

        corner_names = ["TL (0,0)", "TR (6.1,0)", "BR (6.1,13.4)", "BL (0,13.4)"]
        for pt, name in zip(calib_auto.corners_px, corner_names):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(vis, (px, py), 6, (0, 0, 255), -1)
            cv2.putText(vis, name, (px - 35, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 2)

        preview_path = os.path.join("outputs", "tv2_court_calibration_preview.png")
        self.assertTrue(cv2.imwrite(preview_path, vis))
        self.assertTrue(os.path.exists(preview_path))

    def test_realtime_heatmap_engine_600s_and_zone_stats(self) -> None:
        engine = RealtimeHeatmapEngine(self.config)

        # Jump sample rejected from heatmap must not accumulate into grid or active duration
        jump_sample = CourtPositionSample(
            timestamp_sec=0.1,
            dt_sec=0.1,
            raw_xy_m=(3.05, 8.0),
            filtered_xy_m=(3.05, 9.5),
            is_jumping=True,
            accepted_for_heatmap=False,
        )
        engine.update(jump_sample)
        self.assertEqual(engine.total_samples, 1)
        self.assertEqual(engine.jump_samples, 1)
        self.assertEqual(engine.accepted_samples, 0)
        self.assertEqual(float(np.max(engine.grid)), 0.0)

        # Simulate 600 seconds (10 minutes) of near-court footwork at 10 Hz (6000 samples)
        dt = 0.1
        last_xy = (3.05, 10.4)
        for i in range(6000):
            t = (i + 1) * dt
            # Asymmetric near-court rally pattern biased slightly toward mid/back-left
            x_m = 2.85 + 1.95 * math.sin(t * 0.45) + 0.45 * math.cos(t * 1.1)
            y_m = 10.55 + 2.05 * math.cos(t * 0.35) + 0.40 * math.sin(t * 0.9)
            x_m = min(max(x_m, 0.3), 5.8)
            y_m = min(max(y_m, 7.1), 13.1)
            jumping = (i % 150) in (10, 11, 12)
            sample = CourtPositionSample(
                timestamp_sec=t,
                dt_sec=dt,
                raw_xy_m=(x_m, y_m - 0.9 if jumping else y_m),
                filtered_xy_m=last_xy if jumping else (x_m, y_m),
                is_jumping=jumping,
                accepted_for_heatmap=not jumping,
            )
            if not jumping:
                last_xy = (x_m, y_m)
            engine.update(sample)

        stats = engine.get_zone_stats()
        self.assertGreater(stats["active_duration_sec"], 580.0)
        self.assertGreater(stats["total_distance_m"], 500.0)
        self.assertEqual(set(stats["zones_sec"].keys()), set(ZONE_KEYS))
        self.assertEqual(set(stats["zones_pct"].keys()), set(ZONE_KEYS))
        self.assertAlmostEqual(sum(stats["zones_pct"].values()), 100.0, delta=0.2)
        self.assertAlmostEqual(sum(stats["zones_sec"].values()), stats["active_duration_sec"], delta=0.1)
        self.assertIn(stats["dominant_zone"], ZONE_KEYS)

        hm_2d = engine.render_heatmap_2d(current_xy_m=last_xy, is_jumping=False)
        self.assertEqual(hm_2d.shape, (670, 305, 3))

        calib = calibrate_court(self.ref_img, self.config, mode="auto")
        annotated = self.ref_img.copy()
        cv2.polylines(annotated, [calib.corners_px.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.polylines(annotated, [calib.near_court_roi_px], True, (255, 200, 0), 2)
        u_cur, v_cur = project_court_to_image(last_xy, calib.homography_court_to_img)
        cv2.circle(annotated, (int(round(u_cur)), int(round(v_cur))), 7, (0, 255, 255), -1)

        side_by_side = engine.render_side_by_side(
            annotated_frame=annotated,
            current_xy_m=last_xy,
            is_jumping=False,
            elapsed_sec=600.0,
            is_paused=False,
            status_text="Near-Court 10m Sim",
        )
        self.assertEqual(side_by_side.shape[0], annotated.shape[0])
        self.assertGreater(side_by_side.shape[1], annotated.shape[1])

        hm_preview_path = os.path.join("outputs", "tv2_heatmap_preview.png")
        self.assertTrue(cv2.imwrite(hm_preview_path, side_by_side))
        self.assertTrue(os.path.exists(hm_preview_path))

        # Test save_summary in a temp directory (never overwriting TV1's outputs/heatmap_summary.png)
        with tempfile.TemporaryDirectory() as tmp_dir:
            summary = engine.save_summary(tmp_dir)
            self.assertTrue(os.path.exists(summary["heatmap_image"]))
            self.assertTrue(os.path.exists(summary["stats_json"]))
            self.assertIn("zones_pct", summary)


if __name__ == "__main__":
    unittest.main()
