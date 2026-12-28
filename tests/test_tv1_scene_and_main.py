"""Unit tests for TV1 (Leader): SceneFilter and main.py synthetic pipeline."""

from __future__ import annotations

import os
import unittest

import cv2
import numpy as np

from main import load_config, run_synthetic_demo
from src.scene_filter import SceneFilter


class TestTV1SceneFilterAndMain(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config("configs/court_config.yaml")
        cls.ref_img = cv2.imread("assets/reference_camera_angle.jpg")
        assert cls.ref_img is not None, "Missing assets/reference_camera_angle.jpg"

    def test_scene_filter_accepts_main_angle_and_rejects_replays(self) -> None:
        sf = SceneFilter(self.config)
        green_ratio, _ = sf.calibrate(self.ref_img)
        self.assertGreater(green_ratio, 0.35)

        ok_main, score_main, reason_main = sf.check_frame(self.ref_img)
        self.assertTrue(ok_main, f"Main angle rejected: {reason_main}")
        self.assertGreater(score_main, 0.7)

        # Black transition frame must be rejected
        black = np.zeros_like(self.ref_img)
        ok_black, _, reason_black = sf.check_frame(black)
        self.assertFalse(ok_black)
        self.assertEqual(reason_black, "black_or_fade_frame")

        # Close-up red/skin replay frame (no green court) must be rejected
        closeup = np.full_like(self.ref_img, (40, 40, 180))
        ok_close, _, _ = sf.check_frame(closeup)
        self.assertFalse(ok_close)

    def test_main_synthetic_demo_runs(self) -> None:
        res = run_synthetic_demo(self.config, "outputs")
        self.assertTrue(res["is_main_angle"])
        self.assertTrue(os.path.exists(res["preview_path"]))


if __name__ == "__main__":
    unittest.main()
