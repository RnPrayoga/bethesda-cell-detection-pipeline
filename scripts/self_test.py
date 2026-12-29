#!/usr/bin/env python3
"""Unit tests for pure functions in bethesda_pipeline.core."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bethesda_pipeline.core import (
    binary_classifier_filter,
    centroid_ensemble,
    compute_iou_matrix,
    permissive_nms,
    spatial_density_filter,
)


def main() -> None:
    # 1. IoU identity check
    b = np.array([[100.0, 100.0, 100.0, 100.0]])
    assert abs(compute_iou_matrix(b, b)[0, 0] - 1.0) < 1e-9

    # 2. Centroid ensemble merges nearby centers (<= 12 px) and filters weak singletons
    a = pd.DataFrame([
        {"image_id": "img0", "xc": 100.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.8, "clf_score": 0.9},
        {"image_id": "img0", "xc": 300.0, "yc": 300.0, "w": 100, "h": 100, "confidence": 0.2, "clf_score": 0.9},
    ])
    b_df = pd.DataFrame([
        {"image_id": "img0", "xc": 106.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.6, "clf_score": 0.7},
    ])
    ens = centroid_ensemble(a, b_df, distance_px=12.0, single_conf_threshold=0.35)
    assert len(ens) == 1
    assert abs(ens.at[0, "xc"] - 103.0) < 1e-6
    assert abs(ens.at[0, "confidence"] - 0.7) < 1e-6

    # 3. Permissive NMS removes high-overlap duplicates (> 0.75) but keeps adjacent cells
    dup = pd.DataFrame([
        {"image_id": "img0", "xc": 100.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.9, "clf_score": 0.9},
        {"image_id": "img0", "xc": 102.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.5, "clf_score": 0.9},
        {"image_id": "img0", "xc": 140.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.8, "clf_score": 0.9},
    ])
    kept = permissive_nms(dup, iou_threshold=0.75)
    assert len(kept) == 2

    # 4. Spatial density filter enforces 0.1 in dense quadrants (>=30) and 0.001 in sparse quadrants
    dense_rows = [
        {"image_id": "img0", "xc": 50.0 + i, "yc": 50.0, "w": 100, "h": 100, "confidence": 0.05, "clf_score": 0.9}
        for i in range(30)
    ]
    dense_rows.append({"image_id": "img0", "xc": 900.0, "yc": 900.0, "w": 100, "h": 100, "confidence": 0.005, "clf_score": 0.9})
    dens_out = spatial_density_filter(pd.DataFrame(dense_rows))
    assert len(dens_out) == 1 and abs(dens_out.at[0, "xc"] - 900.0) < 1e-6

    # 5. Binary classifier filter removes <0.01 conf with clf_score < 0.05
    clf_df = pd.DataFrame([
        {"image_id": "img0", "xc": 100.0, "yc": 100.0, "w": 100, "h": 100, "confidence": 0.005, "clf_score": 0.02},
        {"image_id": "img0", "xc": 200.0, "yc": 200.0, "w": 100, "h": 100, "confidence": 0.005, "clf_score": 0.08},
        {"image_id": "img0", "xc": 300.0, "yc": 300.0, "w": 100, "h": 100, "confidence": 0.020, "clf_score": 0.01},
    ])
    clf_out = binary_classifier_filter(clf_df)
    assert len(clf_out) == 2

    print("OK: all 5 self-test assertions passed.")


if __name__ == "__main__":
    main()
