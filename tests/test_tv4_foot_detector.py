"""Unit tests for TV4: FootJumpDetector, Annotator helpers, Training helpers, and Colab Notebook."""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np
import yaml

from scripts.annotate_crops import (
    load_annotations_csv,
    pixel_to_rel,
    save_annotations_csv,
)
from scripts.train_foot_jump import (
    augment_sample,
    compute_metrics,
    stratified_split,
)
from src.foot_detector import FootJumpDetector, preprocess_crop_bgr
from src.interfaces import FootPrediction, PlayerDetection


class TestTV4FootDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open("configs/court_config.yaml", "r", encoding="utf-8") as f:
            cls.config = yaml.safe_load(f)
        cls.ref_img = cv2.imread("assets/reference_camera_angle.jpg")
        assert cls.ref_img is not None, "Missing assets/reference_camera_angle.jpg"
        # Near-court player bounding box (with ~12% padding) in reference_camera_angle.jpg
        cls.near_bbox = (424, 290, 548, 498)

    def test_fallback_prediction_on_reference_near_player(self) -> None:
        x1, y1, x2, y2 = self.near_bbox
        crop = self.ref_img[y1:y2, x1:x2]
        det_with_crop = PlayerDetection(
            bbox_xyxy=self.near_bbox,
            confidence=0.95,
            track_id=1,
            crop_bgr=crop,
        )
        det_no_crop = PlayerDetection(
            bbox_xyxy=self.near_bbox,
            confidence=0.95,
            track_id=1,
            crop_bgr=None,
        )

        detector = FootJumpDetector(weights_path=None, config=self.config)
        # Unless trained weights already exist locally, fallback must be active
        if not (
            os.path.isfile(self.config["foot_detector"]["default_weights_onnx"])
            or os.path.isfile(self.config["foot_detector"]["default_weights_pt"])
        ):
            self.assertTrue(detector.is_fallback)

        pred1 = detector.predict(det_with_crop, self.ref_img)
        pred2 = detector.predict(det_no_crop, self.ref_img)

        self.assertIsInstance(pred1, FootPrediction)
        self.assertEqual(pred1.foot_uv_px, pred2.foot_uv_px)
        self.assertEqual(pred1.foot_rel_in_crop, pred2.foot_rel_in_crop)

        x_rel, y_rel = pred1.foot_rel_in_crop
        self.assertGreaterEqual(x_rel, 0.1)
        self.assertLessEqual(x_rel, 0.9)
        self.assertGreaterEqual(y_rel, 0.65)
        self.assertLessEqual(y_rel, 0.98)

        fu, fv = pred1.foot_uv_px
        self.assertGreaterEqual(fu, x1)
        self.assertLessEqual(fu, x2)
        self.assertGreaterEqual(fv, y1)
        self.assertLessEqual(fv, y2)
        self.assertFalse(pred1.is_jumping)

        # Save visual preview artifact for TV4 verification
        os.makedirs("outputs", exist_ok=True)
        vis = self.ref_img.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(vis, (int(round(fu)), int(round(fv))), 6, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"TV4 Foot ({x_rel:.2f}, {y_rel:.2f}) jump={pred1.jump_prob:.2f}",
            (max(10, x1 - 40), max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
        cv2.imwrite("outputs/tv4_ref_foot_prediction.png", vis)

    def test_missing_weights_falls_back_gracefully(self) -> None:
        with self.assertWarns(RuntimeWarning):
            detector = FootJumpDetector(
                weights_path="models/does_not_exist_yet.onnx",
                config=self.config,
            )
        self.assertTrue(detector.is_fallback)
        self.assertEqual(detector.backend, "fallback")

    def test_preprocess_and_onnx_postprocess_path(self) -> None:
        x1, y1, x2, y2 = self.near_bbox
        crop = self.ref_img[y1:y2, x1:x2]
        blob = preprocess_crop_bgr(crop, 128, 256)
        self.assertEqual(blob.shape, (1, 3, 256, 128))
        self.assertEqual(blob.dtype, np.float32)

        detector = FootJumpDetector(weights_path=None, config=self.config)
        mock_net = MagicMock()
        mock_net.forward.return_value = np.array([[0.45, 0.72, 0.88]], dtype=np.float32)
        detector.backend = "onnx"
        detector._onnx_net = mock_net

        det = PlayerDetection(bbox_xyxy=self.near_bbox, confidence=0.9, crop_bgr=crop)
        pred = detector.predict(det, self.ref_img)

        mock_net.setInput.assert_called_once()
        self.assertFalse(pred.is_fallback)
        self.assertTrue(pred.is_jumping)
        self.assertAlmostEqual(pred.jump_prob, 0.88, places=5)
        self.assertAlmostEqual(pred.foot_rel_in_crop[0], 0.45, places=5)
        self.assertAlmostEqual(pred.foot_rel_in_crop[1], 0.72, places=5)
        self.assertAlmostEqual(pred.foot_uv_px[0], x1 + 0.45 * (x2 - x1), places=3)
        self.assertAlmostEqual(pred.foot_uv_px[1], y1 + 0.72 * (y2 - y1), places=3)

    def test_annotator_helpers_and_csv_roundtrip(self) -> None:
        self.assertEqual(pixel_to_rel(0, 0, 101, 201), (0.0, 0.0))
        self.assertEqual(pixel_to_rel(100, 200, 101, 201), (1.0, 1.0))
        self.assertIsNone(pixel_to_rel(50, 210, 100, 200))

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "annotations.csv")
            records = {
                "clip_01.jpg": {
                    "filename": "clip_01.jpg",
                    "x_rel": 0.48,
                    "y_rel": 0.91,
                    "is_jumping": 0,
                    "width": 120,
                    "height": 240,
                },
                "clip_02.jpg": {
                    "filename": "clip_02.jpg",
                    "x_rel": 0.52,
                    "y_rel": 0.74,
                    "is_jumping": 1,
                    "width": 124,
                    "height": 250,
                },
            }
            count = save_annotations_csv(csv_path, records)
            self.assertEqual(count, 2)
            loaded = load_annotations_csv(csv_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded["clip_02.jpg"]["is_jumping"], 1)
            self.assertAlmostEqual(float(loaded["clip_01.jpg"]["y_rel"]), 0.91, places=5)

    def test_training_helpers_without_torch(self) -> None:
        samples = [
            {"filename": f"s{i}.jpg", "x_rel": 0.5, "y_rel": 0.9, "is_jumping": i % 2}
            for i in range(20)
        ]
        tr, va = stratified_split(samples, val_ratio=0.2, seed=42)
        self.assertEqual(len(tr) + len(va), 20)
        self.assertEqual(sum(s["is_jumping"] for s in va), 2)

        img = np.zeros((100, 60, 3), dtype=np.uint8)
        aug_img, ax, ay = augment_sample(img, 0.3, 0.85, np.random.default_rng(123))
        self.assertEqual(aug_img.ndim, 3)
        self.assertGreaterEqual(ax, 0.0)
        self.assertLessEqual(ax, 1.0)
        self.assertGreaterEqual(ay, 0.0)
        self.assertLessEqual(ay, 1.0)

        m = compute_metrics(
            pred_coords=np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32),
            gt_coords=np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32),
            pred_logits=np.array([[-3.0], [3.0]], dtype=np.float32),
            gt_jump=np.array([[0.0], [1.0]], dtype=np.float32),
        )
        self.assertAlmostEqual(m["pixel_err"], 0.0, places=5)
        self.assertAlmostEqual(m["jump_acc"], 1.0, places=5)
        self.assertAlmostEqual(m["jump_f1"], 1.0, places=5)

    def test_colab_notebook_valid_json_and_syntax(self) -> None:
        nb_path = "notebooks/train_foot_jump_colab.ipynb"
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)

        all_source = "\n".join("".join(c.get("source", [])) for c in cells)
        for required_token in (
            "FootJumpNet",
            "SmoothL1Loss",
            "BCEWithLogitsLoss",
            "foot_jump_v2.pt",
            "foot_jump_v2.onnx",
            "readNetFromONNX",
        ):
            self.assertIn(required_token, all_source)

        # Verify every code cell parses as valid Python (ignoring Colab shell/magic lines)
        for idx, cell in enumerate(code_cells):
            lines = [
                ln
                for ln in cell.get("source", [])
                if not ln.lstrip().startswith(("!", "%"))
            ]
            ast.parse("".join(lines), filename=f"{nb_path}#code_cell_{idx}")

    def test_no_forbidden_pose_libraries(self) -> None:
        forbidden_modules = ("mediapipe", "openpose", "mmpose", "ultralytics")
        py_files = [
            "src/foot_detector.py",
            "scripts/annotate_crops.py",
            "scripts/train_foot_jump.py",
        ]

        def _check_ast_imports(source: str, label: str) -> None:
            tree = ast.parse(source, filename=label)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_modules:
                            self.assertNotIn(bad, alias.name.lower(), f"Forbidden import {alias.name} in {label}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for bad in forbidden_modules:
                        self.assertNotIn(bad, node.module.lower(), f"Forbidden import {node.module} in {label}")

        for path in py_files:
            with open(path, "r", encoding="utf-8") as f:
                _check_ast_imports(f.read(), path)

        with open("notebooks/train_foot_jump_colab.ipynb", "r", encoding="utf-8") as f:
            nb = json.load(f)
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                lines = [ln for ln in cell.get("source", []) if not ln.lstrip().startswith(("!", "%"))]
                _check_ast_imports("".join(lines), f"notebook#cell_{idx}")


if __name__ == "__main__":
    unittest.main()
