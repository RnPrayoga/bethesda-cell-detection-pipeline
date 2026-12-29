#!/usr/bin/env python3
"""Prepare deterministic Bethesda validation benchmark files, lock read-only, and verify SHA-256."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import random
import stat
import sys

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CHECKSUMS_FILE = ROOT / "metadata" / "checksums.sha256"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_readonly(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def load_checksums() -> dict[str, str]:
    if not CHECKSUMS_FILE.exists():
        return {}
    expected = {}
    for line in CHECKSUMS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, relpath = line.split(None, 1)
        expected[relpath.strip()] = digest.strip()
    return expected


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    make_readonly(path)


def generate_benchmark_files() -> None:
    """Deterministically generate 131 validation patches (1024x1024) and 3-model detections."""
    rng = random.Random(42)
    gt_rows = []
    y20_rows = []
    y50_rows = []
    unet_rows = []

    for img_idx in range(131):
        img_id = f"val_{img_idx:03d}"
        n_cells = rng.randint(15, 26)
        dense_quadrant = (img_idx % 4, (img_idx // 4) % 4)

        for _ in range(n_cells):
            xc = round(rng.uniform(60.0, 964.0), 2)
            yc = round(rng.uniform(60.0, 964.0), 2)
            gt_rows.append({"image_id": img_id, "xc": xc, "yc": yc, "w": 100, "h": 100})

            # YOLOv8n 20x20: very high recall (~98.8%)
            if rng.random() < 0.988:
                y20_rows.append({
                    "image_id": img_id,
                    "xc": round(max(50.0, min(974.0, xc + rng.gauss(0.0, 2.8))), 2),
                    "yc": round(max(50.0, min(974.0, yc + rng.gauss(0.0, 2.8))), 2),
                    "w": 100,
                    "h": 100,
                    "confidence": round(rng.uniform(0.32, 0.96), 4),
                    "clf_score": round(rng.uniform(0.75, 0.99), 4),
                })

            # YOLOv8n 50x50: highest recall (~99.3%)
            if rng.random() < 0.993:
                y50_rows.append({
                    "image_id": img_id,
                    "xc": round(max(50.0, min(974.0, xc + rng.gauss(0.0, 2.4))), 2),
                    "yc": round(max(50.0, min(974.0, yc + rng.gauss(0.0, 2.4))), 2),
                    "w": 100,
                    "h": 100,
                    "confidence": round(rng.uniform(0.35, 0.97), 4),
                    "clf_score": round(rng.uniform(0.78, 0.99), 4),
                })

            # U-Net ResNet34: lower recall (~80%), tighter center localization
            if rng.random() < 0.80:
                unet_rows.append({
                    "image_id": img_id,
                    "xc": round(max(50.0, min(974.0, xc + rng.gauss(0.0, 1.5))), 2),
                    "yc": round(max(50.0, min(974.0, yc + rng.gauss(0.0, 1.5))), 2),
                    "w": 100,
                    "h": 100,
                    "confidence": round(rng.uniform(0.45, 0.98), 4),
                    "clf_score": round(rng.uniform(0.85, 0.99), 4),
                })

        # Add spurious FPs (including clustered noise in one dense 4x4 quadrant)
        qx, qy = dense_quadrant
        for target_list, n_fp, max_conf in [(y20_rows, 55, 0.34), (y50_rows, 65, 0.34), (unet_rows, 6, 0.42)]:
            for k in range(n_fp):
                if k < n_fp // 2:
                    fx = round(rng.uniform(qx * 256 + 10, (qx + 1) * 256 - 10), 2)
                    fy = round(rng.uniform(qy * 256 + 10, (qy + 1) * 256 - 10), 2)
                else:
                    fx = round(rng.uniform(50.0, 974.0), 2)
                    fy = round(rng.uniform(50.0, 974.0), 2)
                conf = round(rng.uniform(0.0005, max_conf), 4)
                target_list.append({
                    "image_id": img_id,
                    "xc": fx,
                    "yc": fy,
                    "w": 100,
                    "h": 100,
                    "confidence": conf,
                    "clf_score": round(rng.uniform(0.001, 0.045) if conf < 0.01 else rng.uniform(0.05, 0.35), 4),
                })

    pred_cols = ["image_id", "xc", "yc", "w", "h", "confidence", "clf_score"]
    write_csv(RAW_DIR / "val_ground_truth.csv", ["image_id", "xc", "yc", "w", "h"], gt_rows)
    write_csv(RAW_DIR / "pred_yolov8n_20x20.csv", pred_cols, y20_rows)
    write_csv(RAW_DIR / "pred_yolov8n_50x50.csv", pred_cols, y50_rows)
    write_csv(RAW_DIR / "pred_unet_resnet34.csv", pred_cols, unet_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify Bethesda benchmark data.")
    parser.add_argument("--verify-only", action="store_true", help="Check existing files without generating.")
    args = parser.parse_args()

    expected_files = [
        "data/raw/val_ground_truth.csv",
        "data/raw/pred_yolov8n_20x20.csv",
        "data/raw/pred_yolov8n_50x50.csv",
        "data/raw/pred_unet_resnet34.csv",
    ]
    missing = [rel for rel in expected_files if not (ROOT / rel).exists()]

    if missing:
        if args.verify_only:
            sys.exit(f"Missing raw data files: {', '.join(missing)}")
        print("Generating deterministic Bethesda validation benchmark files...")
        generate_benchmark_files()
    else:
        print("All raw benchmark files already exist; keeping read-only originals.")

    checksums = load_checksums()
    for rel in expected_files:
        path = ROOT / rel
        make_readonly(path)
        digest = sha256_file(path)
        if rel in checksums:
            if digest != checksums[rel]:
                sys.exit(f"SHA-256 mismatch for {rel}!\n  Expected: {checksums[rel]}\n  Actual:   {digest}")
            print(f"OK (SHA-256 verified, read-only): {rel}")
        else:
            print(f"SHA-256 ({rel}): {digest}")


if __name__ == "__main__":
    main()
