"""Fast 1-Click OpenCV Annotation Tool for Stage 2 FootJumpNet (TV4).

Controls:
  - Left Click  : Mark midpoint of feet ON GROUND (is_jumping = 0) & auto-next
  - Right Click : Mark midpoint of feet JUMPING   (is_jumping = 1) & auto-next
  - Z           : Undo last annotation and return to that crop
  - S           : Save annotations.csv immediately
  - N / Space   : Skip / Next crop without changing label
  - P / B       : Previous crop
  - Q / ESC     : Save annotations.csv and quit

Usage:
  python scripts/annotate_crops.py --crops-dir data/crops --output data/crops/annotations.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CSV_FIELDNAMES = ["filename", "x_rel", "y_rel", "is_jumping", "width", "height"]


def imread_safe(path: str) -> Optional[np.ndarray]:
    """Read image safely even if path contains Unicode characters on Windows."""
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size > 0:
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except OSError:
        pass
    return None


def list_image_files(crops_dir: str) -> List[str]:
    """Return sorted relative image paths (with forward slashes) inside crops_dir."""
    if not os.path.isdir(crops_dir):
        return []
    found: List[str] = []
    for root, _, files in os.walk(crops_dir):
        for fname in files:
            if fname.lower().endswith(IMAGE_EXTENSIONS):
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, crops_dir).replace("\\", "/")
                found.append(rel_path)
    found.sort()
    return found


def pixel_to_rel(
    click_x: int, click_y: int, disp_w: int, disp_h: int
) -> Optional[Tuple[float, float]]:
    """Convert display-canvas click (x, y) to normalized (x_rel, y_rel) in [0, 1]."""
    if disp_w <= 0 or disp_h <= 0:
        return None
    if click_x < 0 or click_x >= disp_w or click_y < 0 or click_y >= disp_h:
        return None
    x_rel = float(np.clip(click_x / float(max(1, disp_w - 1)), 0.0, 1.0))
    y_rel = float(np.clip(click_y / float(max(1, disp_h - 1)), 0.0, 1.0))
    return round(x_rel, 6), round(y_rel, 6)


def load_annotations_csv(csv_path: str) -> Dict[str, Dict[str, object]]:
    """Load existing annotations CSV keyed by normalized relative filename."""
    records: Dict[str, Dict[str, object]] = {}
    if not os.path.isfile(csv_path):
        return records
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = str(row.get("filename", "")).strip().replace("\\", "/")
            if not fname:
                continue
            records[fname] = {
                "filename": fname,
                "x_rel": float(row["x_rel"]),
                "y_rel": float(row["y_rel"]),
                "is_jumping": int(row["is_jumping"]),
                "width": int(float(row.get("width", 0))),
                "height": int(float(row.get("height", 0))),
            }
    return records


def save_annotations_csv(
    csv_path: str, records: Dict[str, Dict[str, object]]
) -> int:
    """Save annotations dict to CSV sorted by filename. Returns saved row count."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    sorted_keys = sorted(records.keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for key in sorted_keys:
            row = records[key]
            writer.writerow(
                {
                    "filename": row["filename"],
                    "x_rel": f"{float(row['x_rel']):.6f}",
                    "y_rel": f"{float(row['y_rel']):.6f}",
                    "is_jumping": int(row["is_jumping"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
            )
    return len(sorted_keys)


def _render_canvas(
    img_bgr: np.ndarray,
    disp_w: int,
    disp_h: int,
    rel_name: str,
    idx: int,
    total: int,
    records: Dict[str, Dict[str, object]],
    status_msg: str,
) -> np.ndarray:
    resized = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

    # Draw existing annotation if present
    existing = records.get(rel_name)
    if existing is not None:
        px = int(round(float(existing["x_rel"]) * max(1, disp_w - 1)))
        py = int(round(float(existing["y_rel"]) * max(1, disp_h - 1)))
        is_jump = int(existing["is_jumping"]) == 1
        clr = (0, 60, 255) if is_jump else (0, 230, 0)
        cv2.circle(resized, (px, py), 8, clr, 2)
        cv2.drawMarker(resized, (px, py), clr, cv2.MARKER_CROSS, 18, 2)
        lbl = "JUMP (1)" if is_jump else "GROUND (0)"
        cv2.putText(
            resized,
            lbl,
            (max(6, px - 40), max(22, py - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            clr,
            2,
        )

    # Dedicated HUD footer below crop (clicks here are ignored)
    hud_h = 90
    canvas_w = max(disp_w, 560)
    canvas = np.full((disp_h + hud_h, canvas_w, 3), (28, 28, 32), dtype=np.uint8)
    x_offset = (canvas_w - disp_w) // 2
    canvas[:disp_h, x_offset : x_offset + disp_w] = resized

    n_total_lbl = len(records)
    n_jump = sum(1 for r in records.values() if int(r["is_jumping"]) == 1)
    n_ground = n_total_lbl - n_jump

    line1 = f"[{idx + 1}/{total}] {rel_name} | Labeled: {n_total_lbl} (G:{n_ground}, J:{n_jump})"
    line2 = "L-Click: GROUND (0) | R-Click: JUMP (1) | Z: Undo | S: Save | N: Skip | P: Prev | Q: Quit"
    cv2.putText(canvas, line1, (10, disp_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
    cv2.putText(canvas, line2, (10, disp_h + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 210, 255), 1)
    if status_msg:
        cv2.putText(canvas, status_msg, (10, disp_h + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 160), 1)

    return canvas


def run_annotator(
    crops_dir: str,
    output_csv: str,
    display_height: int = 640,
    resume: bool = True,
) -> None:
    files = list_image_files(crops_dir)
    if not files:
        print(f"No crop images found in '{crops_dir}'. Place .jpg/.png crops there first.")
        return

    records = load_annotations_csv(output_csv) if resume else {}
    undo_stack: List[Tuple[int, str, Optional[Dict[str, object]]]] = []

    # Start at first unlabeled image if resuming
    idx = 0
    if resume and records:
        for i, rel in enumerate(files):
            if rel not in records:
                idx = i
                break

    window_name = "TV4 FootJumpNet 1-Click Annotator"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    state = {
        "idx": idx,
        "disp_w": 320,
        "disp_h": display_height,
        "x_offset": 0,
        "orig_w": 0,
        "orig_h": 0,
        "status": "Ready. Left-click = GROUND (0), Right-click = JUMP (1).",
        "dirty_clicks": 0,
        "need_redraw": True,
    }

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        local_x = x - int(state["x_offset"])
        rel_coords = pixel_to_rel(
            local_x, y, int(state["disp_w"]), int(state["disp_h"])
        )
        if rel_coords is None:
            return

        cur_idx = int(state["idx"])
        rel_name = files[cur_idx]
        is_jumping = 1 if event == cv2.EVENT_RBUTTONDOWN else 0
        prev_record = records.get(rel_name)
        undo_stack.append((cur_idx, rel_name, dict(prev_record) if prev_record else None))

        records[rel_name] = {
            "filename": rel_name,
            "x_rel": rel_coords[0],
            "y_rel": rel_coords[1],
            "is_jumping": is_jumping,
            "width": int(state["orig_w"]),
            "height": int(state["orig_h"]),
        }
        state["dirty_clicks"] = int(state["dirty_clicks"]) + 1
        tag = "JUMP(1)" if is_jumping == 1 else "GROUND(0)"
        state["status"] = f"Labeled {rel_name} -> {tag} ({rel_coords[0]:.3f}, {rel_coords[1]:.3f})"

        if int(state["dirty_clicks"]) >= 20:
            save_annotations_csv(output_csv, records)
            state["dirty_clicks"] = 0
            state["status"] += " [Auto-saved]"

        if cur_idx < len(files) - 1:
            state["idx"] = cur_idx + 1
        else:
            state["status"] += " | Reached last crop! Press S or Q to save."
        state["need_redraw"] = True

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            cur_idx = int(state["idx"])
            rel_name = files[cur_idx]
            full_path = os.path.join(crops_dir, rel_name.replace("/", os.sep))
            img = imread_safe(full_path)
            if img is None:
                state["status"] = f"Skipped unreadable image: {rel_name}"
                if cur_idx < len(files) - 1:
                    state["idx"] = cur_idx + 1
                    continue
                break

            orig_h, orig_w = img.shape[:2]
            disp_h = max(256, int(display_height))
            disp_w = max(128, int(round(orig_w * (disp_h / float(max(1, orig_h))))))
            canvas_w = max(disp_w, 560)
            state["disp_w"] = disp_w
            state["disp_h"] = disp_h
            state["x_offset"] = (canvas_w - disp_w) // 2
            state["orig_w"] = orig_w
            state["orig_h"] = orig_h

            canvas = _render_canvas(
                img,
                disp_w,
                disp_h,
                rel_name,
                cur_idx,
                len(files),
                records,
                str(state["status"]),
            )
            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                saved = save_annotations_csv(output_csv, records)
                print(f"Saved {saved} annotations to {output_csv}")
                break
            elif key in (ord("s"), ord("S")):
                saved = save_annotations_csv(output_csv, records)
                state["dirty_clicks"] = 0
                state["status"] = f"Saved {saved} rows -> {output_csv}"
            elif key in (ord("z"), ord("Z")):
                if undo_stack:
                    prev_idx, prev_name, prev_rec = undo_stack.pop()
                    if prev_rec is None:
                        records.pop(prev_name, None)
                    else:
                        records[prev_name] = prev_rec
                    state["idx"] = prev_idx
                    state["status"] = f"Undid {prev_name}"
                else:
                    state["status"] = "Nothing to undo."
            elif key in (ord("n"), ord("N"), ord(" ")):
                if cur_idx < len(files) - 1:
                    state["idx"] = cur_idx + 1
                    state["status"] = "Skipped."
            elif key in (ord("p"), ord("P"), ord("b"), ord("B")):
                if cur_idx > 0:
                    state["idx"] = cur_idx - 1
                    state["status"] = "Moved back."
    finally:
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TV4 1-Click OpenCV Foot & Jump Annotation Tool"
    )
    parser.add_argument(
        "--crops-dir",
        default="data/crops",
        help="Directory containing extracted player crops",
    )
    parser.add_argument(
        "--output",
        default="data/crops/annotations.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--display-height",
        type=int,
        default=640,
        help="Display crop height in pixels (default: 640)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh without loading existing annotations.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_annotator(
        crops_dir=args.crops_dir,
        output_csv=args.output,
        display_height=args.display_height,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
