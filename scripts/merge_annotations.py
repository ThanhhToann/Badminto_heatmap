"""Merge annotation CSV files from 5 team members into data/crops/annotations.csv."""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Dict, List

CSV_FIELDNAMES = ["filename", "x_rel", "y_rel", "is_jumping", "width", "height"]


def merge_csv_files(input_dir: str, crops_dir: str, output_csv: str) -> Dict[str, int]:
    csv_files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"Khong tim thay file CSV nao trong: {input_dir}")

    merged: Dict[str, Dict[str, str]] = {}
    missing_images = 0
    duplicates = 0

    for fp in csv_files:
        with open(fp, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_name = (row.get("filename") or "").strip()
                if not raw_name:
                    continue
                fname = os.path.basename(raw_name.replace("\\", "/"))
                if crops_dir and not os.path.exists(os.path.join(crops_dir, fname)):
                    missing_images += 1
                    continue
                if fname in merged:
                    duplicates += 1
                merged[fname] = {
                    "filename": fname,
                    "x_rel": f"{float(row['x_rel']):.6f}",
                    "y_rel": f"{float(row['y_rel']):.6f}",
                    "is_jumping": str(int(row["is_jumping"])),
                    "width": str(int(row.get("width", 0))),
                    "height": str(int(row.get("height", 0))),
                }

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for fname in sorted(merged.keys()):
            writer.writerow(merged[fname])

    n_jump = sum(1 for r in merged.values() if r["is_jumping"] == "1")
    n_ground = len(merged) - n_jump
    return {
        "files_merged": len(csv_files),
        "total_rows": len(merged),
        "ground": n_ground,
        "jumping": n_jump,
        "duplicates_overwritten": duplicates,
        "missing_images_skipped": missing_images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge 5-member annotation CSVs")
    parser.add_argument("--input-dir", default="data/label_packages/results")
    parser.add_argument("--crops-dir", default="data/crops")
    parser.add_argument("--output", default="data/crops/annotations.csv")
    args = parser.parse_args()

    stats = merge_csv_files(args.input_dir, args.crops_dir, args.output)
    print("Merge thanh cong ->", args.output)
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
