"""Unit tests for TV3: NearCourtPlayerTracker & extract_crops CLI."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.extract_crops import build_fallback_calibration, main as extract_crops_main
from src.interfaces import CourtCalibration, PlayerDetection
from src.player_tracker import NearCourtPlayerTracker, compute_iou


def _build_reference_calibration(frame_bgr: np.ndarray, config: dict) -> CourtCalibration:
    """Build accurate CourtCalibration for assets/reference_camera_angle.jpg (or via TV2 if present)."""
    try:
        from src.court_detector import calibrate_court  # type: ignore

        return calibrate_court(frame_bgr, config, mode="auto")
    except Exception:
        pass

    # Measured outer doubles court corners [TL, TR, BR, BL] on reference_camera_angle.jpg
    corners = np.array(
        [[275.0, 246.0], [740.0, 246.0], [861.0, 545.0], [167.0, 545.0]],
        dtype=np.float32,
    )
    return build_fallback_calibration(frame_bgr, config, manual_corners=corners)


def _draw_synthetic_court_frame(
    near_center: tuple[int, int] | None,
    far_center: tuple[int, int] | None,
    width: int = 1024,
    height: int = 575,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic broadcast badminton court frame + corners for multi-frame tests."""
    frame = np.full((height, width, 3), (42, 42, 165), dtype=np.uint8)  # red surround
    corners = np.array([[275, 246], [740, 246], [861, 545], [167, 545]], dtype=np.float32)

    # Green court mat extending slightly outside lines
    mat_poly = np.array([[235, 232], [780, 232], [935, 570], [95, 570]], dtype=np.int32)
    cv2.fillPoly(frame, [mat_poly], (95, 130, 45))
    cv2.polylines(frame, [corners.astype(np.int32)], True, (245, 245, 245), 2)
    cv2.line(frame, (226, 360), (795, 360), (245, 245, 245), 2)  # net line

    # Static umpire on right & service judge on left (must be ignored)
    cv2.rectangle(frame, (910, 180), (960, 290), (220, 220, 220), -1)
    cv2.rectangle(frame, (45, 250), (90, 350), (220, 220, 220), -1)

    if far_center is not None:
        fx, fy = far_center
        cv2.rectangle(frame, (fx - 18, fy - 95), (fx + 18, fy), (40, 40, 200), -1)

    if near_center is not None:
        nx, ny = near_center
        # White-shirt near-court player
        cv2.rectangle(frame, (nx - 32, ny - 155), (nx + 32, ny - 10), (235, 235, 235), -1)
        cv2.circle(frame, (nx, ny - 165), 12, (80, 120, 170), -1)
        cv2.rectangle(frame, (nx - 26, ny - 12), (nx - 10, ny), (40, 50, 210), -1)
        cv2.rectangle(frame, (nx + 10, ny - 12), (nx + 26, ny), (40, 50, 210), -1)

    return frame, corners


class TestTV3PlayerTracker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open("configs/court_config.yaml", "r", encoding="utf-8") as f:
            cls.config = yaml.safe_load(f)
        cls.ref_img = cv2.imread("assets/reference_camera_angle.jpg")
        assert cls.ref_img is not None, "Missing assets/reference_camera_angle.jpg"
        cls.calib = _build_reference_calibration(cls.ref_img, cls.config)

    def test_reference_image_locks_near_white_player_and_ignores_others(self) -> None:
        tracker = NearCourtPlayerTracker(self.config, backend="auto")
        self.assertEqual(tracker.backend_name, "opencv_hybrid")

        det = tracker.update(self.ref_img, self.calib)
        self.assertIsNotNone(det, "Tracker failed to detect near-court player on reference image")
        assert isinstance(det, PlayerDetection)

        x1, y1, x2, y2 = det.bbox_xyxy
        self.assertIsNotNone(det.crop_bgr)
        assert det.crop_bgr is not None
        self.assertEqual(det.crop_bgr.shape[:2], (y2 - y1, x2 - x1))
        self.assertEqual(det.track_id, 1)
        self.assertGreater(det.confidence, 0.4)

        # Foot point must be inside near_court_roi_px
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        foot_pt = (float(cx), float(y2))
        self.assertGreaterEqual(
            cv2.pointPolygonTest(self.calib.near_court_roi_px, foot_pt, False),
            0,
            f"Detected foot {foot_pt} is outside near_court_roi_px",
        )

        # Verify lock onto white near-court player (around x=420..550, y=280..510)
        iou_with_near = compute_iou((x1, y1, x2, y2), (424, 289, 546, 499))
        self.assertGreater(
            iou_with_near,
            0.55,
            f"Expected lock onto near-court white player, got bbox={(x1, y1, x2, y2)}",
        )

        # Verify zero overlap with far-court red player (524..562, 236..331), umpire (x>870), service judge (x<120)
        far_player_box = (520, 230, 566, 332)
        self.assertLess(compute_iou((x1, y1, x2, y2), far_player_box), 0.10)
        self.assertLess(x2, 850, "Must ignore right-side umpire on high chair")
        self.assertGreater(x1, 120, "Must ignore left-side service judge")
        self.assertGreater(cy, 330, "Must ignore back line judges / far court")

        # Verify crop contains white jersey pixels (high V, low S in HSV)
        crop_hsv = cv2.cvtColor(det.crop_bgr, cv2.COLOR_BGR2HSV)
        white_mask = (crop_hsv[:, :, 1] < 65) & (crop_hsv[:, :, 2] > 175)
        white_ratio = float(np.mean(white_mask))
        self.assertGreater(
            white_ratio, 0.10, f"Expected white-jersey player crop, white_ratio={white_ratio:.3f}"
        )

        # Also verify tracker works under fallback ratio calibration
        fallback_calib = build_fallback_calibration(self.ref_img, self.config)
        tracker_fb = NearCourtPlayerTracker(self.config, backend="opencv_hybrid")
        det_fb = tracker_fb.update(self.ref_img, fallback_calib)
        self.assertIsNotNone(det_fb)
        assert det_fb is not None
        self.assertGreater(compute_iou(det_fb.bbox_xyxy, (424, 289, 546, 499)), 0.50)

        # Save visualization to outputs/tv3_near_player_detection.png
        vis = self.ref_img.copy()
        cv2.polylines(vis, [self.calib.corners_px.astype(np.int32)], True, (0, 200, 0), 2)
        cv2.polylines(vis, [self.calib.near_court_roi_px.astype(np.int32)], True, (0, 220, 255), 2)

        # Mark ignored far-court player & officials for visual clarity
        for label, box in [
            ("IGNORED: Far Player", (515, 175, 585, 334)),
            ("IGNORED: Umpire", (875, 130, 965, 290)),
            ("IGNORED: Service Judge", (28, 240, 115, 365)),
        ]:
            ix1, iy1, ix2, iy2 = box
            cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (0, 0, 220), 1)
            cv2.putText(vis, label, (ix1, max(18, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)

        # Draw locked near-court player bbox & foot anchor
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.circle(vis, (int(round(cx)), y2), 6, (0, 255, 255), -1)
        cv2.putText(
            vis,
            f"TV3 Near Player (ID={det.track_id}, conf={det.confidence:.2f})",
            (max(10, x1 - 40), max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 0),
            2,
        )

        # Overlay small crop preview in top-right corner below broadcast logos
        crop_preview = cv2.resize(det.crop_bgr, (96, 160))
        vis[395:555, 912:1008] = crop_preview
        cv2.rectangle(vis, (912, 395), (1008, 555), (0, 255, 0), 2)
        cv2.putText(vis, "Crop", (935, 388), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        os.makedirs("outputs", exist_ok=True)
        out_path = os.path.join("outputs", "tv3_near_player_detection.png")
        self.assertTrue(cv2.imwrite(out_path, vis))
        self.assertTrue(os.path.exists(out_path))

    def test_multiframe_tracking_reset_and_negative_frames(self) -> None:
        tracker = NearCourtPlayerTracker(self.config, backend="opencv_hybrid")
        _, corners = _draw_synthetic_court_frame((500, 480), (540, 320))
        calib = build_fallback_calibration(self.ref_img, self.config, manual_corners=corners)

        # Track moving near-court player across 10 frames (warming up MOG2 too)
        prev_cx = None
        for i in range(10):
            nx = 450 + i * 10
            ny = 480 - (i % 3) * 6
            fx = 580 - i * 8
            frame, _ = _draw_synthetic_court_frame((nx, ny), (fx, 315))
            det = tracker.update(frame, calib)
            self.assertIsNotNone(det, f"Lost near-court player at frame {i}")
            assert det is not None
            cx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
            if prev_cx is not None:
                self.assertGreaterEqual(cx, prev_cx - 5.0)
            prev_cx = cx

        # Frame with ONLY far-court player must return None
        far_only, _ = _draw_synthetic_court_frame(None, (520, 315))
        self.assertIsNone(tracker.update(far_only, calib))

        # Black frame must return None
        black = np.zeros_like(self.ref_img)
        self.assertIsNone(tracker.update(black, calib))

        # Reset clears internal state
        tracker.reset()
        self.assertEqual(tracker._frame_count, 0)
        self.assertIsNone(tracker._ema_bbox)
        self.assertIsNone(tracker._last_bbox)

    def test_yolo_backend_raises_when_unavailable(self) -> None:
        try:
            import ultralytics  # type: ignore  # noqa: F401
            self.skipTest("ultralytics is installed in this environment")
        except ImportError:
            with self.assertRaises(ImportError):
                NearCourtPlayerTracker(self.config, backend="yolo")

    def test_extract_crops_cli_stride_and_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "synth_train.avi")
            crops_dir = os.path.join(tmpdir, "crops")
            manifest_path = os.path.join(crops_dir, "crops_manifest.csv")

            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(video_path, fourcc, 10.0, (1024, 575))
            self.assertTrue(writer.isOpened(), "Failed to open temporary VideoWriter")

            # 12 frames: first 6 frames move significantly, last 6 frames are frozen duplicates
            positions = [
                (440, 475), (445, 475), (470, 470), (475, 470), (505, 465), (510, 465),
                (510, 465), (510, 465), (510, 465), (510, 465), (510, 465), (510, 465),
            ]
            for nx, ny in positions:
                frame, _ = _draw_synthetic_court_frame((nx, ny), (540, 315))
                writer.write(frame)
            writer.release()

            extract_crops_main(
                [
                    "--video",
                    video_path,
                    "--config",
                    "configs/court_config.yaml",
                    "--output-dir",
                    crops_dir,
                    "--manifest",
                    manifest_path,
                    "--stride",
                    "2",
                    "--min-motion-diff",
                    "4.0",
                    "--min-bbox-shift",
                    "3.0",
                    "--backend",
                    "opencv_hybrid",
                ]
            )

            self.assertTrue(os.path.exists(manifest_path))
            with open(manifest_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            # Stride=2 over 12 frames -> 6 candidate indices (0,2,4,6,8,10),
            # but frozen duplicate frames 6, 8, 10 should be deduplicated -> fewer than 6 crops.
            self.assertGreaterEqual(len(rows), 2)
            self.assertLess(len(rows), 6, f"Expected static duplicates filtered, got {len(rows)} rows")
            for row in rows:
                crop_file = Path(crops_dir) / row["crop_filename"]
                self.assertTrue(crop_file.exists())
                img = cv2.imread(str(crop_file))
                self.assertIsNotNone(img)


if __name__ == "__main__":
    unittest.main()
