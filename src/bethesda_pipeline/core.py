"""Core CPU-reproducible algorithms for Amster & Polotto (2026) Bethesda cell detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRED_COLS = ["image_id", "xc", "yc", "w", "h", "confidence", "clf_score"]


def _ensure_pred_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "clf_score" not in out.columns:
        out["clf_score"] = 1.0
    if len(out) == 0:
        return pd.DataFrame(columns=PRED_COLS)
    return out[PRED_COLS]


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two arrays of [xc, yc, w, h] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1 = boxes_a[:, 0] - boxes_a[:, 2] / 2.0
    ay1 = boxes_a[:, 1] - boxes_a[:, 3] / 2.0
    ax2 = boxes_a[:, 0] + boxes_a[:, 2] / 2.0
    ay2 = boxes_a[:, 1] + boxes_a[:, 3] / 2.0

    bx1 = boxes_b[:, 0] - boxes_b[:, 2] / 2.0
    by1 = boxes_b[:, 1] - boxes_b[:, 3] / 2.0
    bx2 = boxes_b[:, 0] + boxes_b[:, 2] / 2.0
    by2 = boxes_b[:, 1] + boxes_b[:, 3] / 2.0

    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def centroid_ensemble(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    distance_px: float = 12.0,
    single_conf_threshold: float = 0.35,
    box_size: float = 100.0,
) -> pd.DataFrame:
    """Merge detections from two models via Euclidean centroid proximity."""
    a = _ensure_pred_schema(df_a)
    b = _ensure_pred_schema(df_b)
    all_images = sorted(set(a["image_id"]).union(set(b["image_id"])))
    merged_rows: list[dict] = []

    for img_id in all_images:
        ga = a[a["image_id"] == img_id].reset_index(drop=True)
        gb = b[b["image_id"] == img_id].reset_index(drop=True)

        matched_a: set[int] = set()
        matched_b: set[int] = set()

        if len(ga) > 0 and len(gb) > 0:
            ca = ga[["xc", "yc"]].to_numpy(dtype=np.float64)
            cb = gb[["xc", "yc"]].to_numpy(dtype=np.float64)
            dist = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)

            pairs = np.argwhere(dist <= distance_px)
            if len(pairs) > 0:
                order = np.argsort(dist[pairs[:, 0], pairs[:, 1]])
                for idx in order:
                    i, j = int(pairs[idx, 0]), int(pairs[idx, 1])
                    if i in matched_a or j in matched_b:
                        continue
                    matched_a.add(i)
                    matched_b.add(j)
                    merged_rows.append({
                        "image_id": img_id,
                        "xc": round(float(0.5 * (ga.at[i, "xc"] + gb.at[j, "xc"])), 2),
                        "yc": round(float(0.5 * (ga.at[i, "yc"] + gb.at[j, "yc"])), 2),
                        "w": box_size,
                        "h": box_size,
                        "confidence": round(float(0.5 * (ga.at[i, "confidence"] + gb.at[j, "confidence"])), 4),
                        "clf_score": round(float(0.5 * (ga.at[i, "clf_score"] + gb.at[j, "clf_score"])), 4),
                    })

        for i in range(len(ga)):
            if i not in matched_a and float(ga.at[i, "confidence"]) >= single_conf_threshold:
                merged_rows.append(ga.iloc[i].to_dict())
        for j in range(len(gb)):
            if j not in matched_b and float(gb.at[j, "confidence"]) >= single_conf_threshold:
                merged_rows.append(gb.iloc[j].to_dict())

    if not merged_rows:
        return pd.DataFrame(columns=PRED_COLS)
    return pd.DataFrame(merged_rows)[PRED_COLS]


def permissive_nms(df: pd.DataFrame, iou_threshold: float = 0.75) -> pd.DataFrame:
    """Step 1: Confidence-ranked Non-Maximum Suppression with permissive IoU threshold."""
    data = _ensure_pred_schema(df)
    if len(data) == 0:
        return data

    kept_frames: list[pd.DataFrame] = []
    for _, grp in data.groupby("image_id", sort=True):
        grp = grp.sort_values("confidence", ascending=False).reset_index(drop=True)
        boxes = grp[["xc", "yc", "w", "h"]].to_numpy(dtype=np.float64)
        iou = compute_iou_matrix(boxes, boxes)
        suppressed = np.zeros(len(grp), dtype=bool)
        keep_idx: list[int] = []

        for i in range(len(grp)):
            if suppressed[i]:
                continue
            keep_idx.append(i)
            suppressed |= iou[i] > iou_threshold
            suppressed[i] = False

        kept_frames.append(grp.iloc[keep_idx])

    return pd.concat(kept_frames, ignore_index=True)[PRED_COLS]


def spatial_density_filter(
    df: pd.DataFrame,
    image_width: int = 1024,
    image_height: int = 1024,
    grid_size: int = 4,
    dense_count_threshold: int = 30,
    dense_conf_threshold: float = 0.1,
    sparse_conf_threshold: float = 0.001,
) -> pd.DataFrame:
    """Step 2: 4x4 quadrant spatial density filtering."""
    data = _ensure_pred_schema(df)
    if len(data) == 0:
        return data

    qx = np.clip((data["xc"].to_numpy() / (image_width / grid_size)).astype(int), 0, grid_size - 1)
    qy = np.clip((data["yc"].to_numpy() / (image_height / grid_size)).astype(int), 0, grid_size - 1)
    tmp = data.copy()
    tmp["_qx"] = qx
    tmp["_qy"] = qy
    counts = tmp.groupby(["image_id", "_qx", "_qy"])["xc"].transform("count")
    thresholds = np.where(counts >= dense_count_threshold, dense_conf_threshold, sparse_conf_threshold)
    filtered = tmp[tmp["confidence"].to_numpy() >= thresholds]
    return filtered[PRED_COLS].reset_index(drop=True)


def binary_classifier_filter(
    df: pd.DataFrame,
    trigger_conf: float = 0.01,
    binary_threshold: float = 0.05,
) -> pd.DataFrame:
    """Step 3: EfficientNet-B0 binary classification refinement for low-confidence detections."""
    data = _ensure_pred_schema(df)
    if len(data) == 0:
        return data
    keep_mask = (data["confidence"] >= trigger_conf) | (data["clf_score"] >= binary_threshold)
    return data[keep_mask].reset_index(drop=True)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_levels = np.linspace(0.0, 1.0, 101)
    interp_prec = np.interp(recall_levels, mrec, mpre)
    return float(np.mean(interp_prec))


def evaluate_predictions(
    preds_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    eval_iou_threshold: float = 0.50,
    map_iou_thresholds: list[float] | None = None,
) -> dict[str, float | int]:
    """Compute TP, FP, Recall, Precision, F1 (at eval_iou_threshold) and mAP50-95."""
    if map_iou_thresholds is None:
        map_iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]

    total_gt = len(gt_df)
    if total_gt == 0:
        return {"tp": 0, "fp": len(preds_df), "recall": 0.0, "precision": 0.0, "f1": 0.0, "map50_95": 0.0}

    preds = _ensure_pred_schema(preds_df)
    if len(preds) == 0:
        return {"tp": 0, "fp": 0, "recall": 0.0, "precision": 0.0, "f1": 0.0, "map50_95": 0.0}

    gt_by_img = {
        img_id: grp[["xc", "yc", "w", "h"]].to_numpy(dtype=np.float64)
        for img_id, grp in gt_df.groupby("image_id")
    }
    pred_by_img = {
        img_id: grp.sort_values("confidence", ascending=False).reset_index(drop=True)
        for img_id, grp in preds.groupby("image_id")
    }

    aps: list[float] = []
    summary_tp = 0
    summary_fp = 0

    for iou_t in map_iou_thresholds:
        confs_all: list[float] = []
        tps_all: list[int] = []

        for img_id, pgrp in pred_by_img.items():
            pboxes = pgrp[["xc", "yc", "w", "h"]].to_numpy(dtype=np.float64)
            pconfs = pgrp["confidence"].to_numpy(dtype=np.float64)
            gboxes = gt_by_img.get(img_id)

            if gboxes is None or len(gboxes) == 0:
                confs_all.extend(pconfs.tolist())
                tps_all.extend([0] * len(pconfs))
                continue

            iou_mat = compute_iou_matrix(pboxes, gboxes)
            matched_gt = np.zeros(len(gboxes), dtype=bool)

            for i in range(len(pboxes)):
                best_j = int(np.argmax(iou_mat[i]))
                best_iou = float(iou_mat[i, best_j])
                if best_iou >= iou_t and not matched_gt[best_j]:
                    matched_gt[best_j] = True
                    tps_all.append(1)
                else:
                    tps_all.append(0)
                confs_all.append(float(pconfs[i]))

        order = np.argsort(-np.asarray(confs_all, dtype=np.float64))
        tp_sorted = np.asarray(tps_all, dtype=np.float64)[order]
        fp_sorted = 1.0 - tp_sorted
        cum_tp = np.cumsum(tp_sorted)
        cum_fp = np.cumsum(fp_sorted)
        recalls = cum_tp / total_gt
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        aps.append(_compute_ap(recalls, precisions))

        if abs(iou_t - eval_iou_threshold) < 1e-9:
            summary_tp = int(cum_tp[-1])
            summary_fp = int(cum_fp[-1])

    recall = summary_tp / total_gt
    precision = summary_tp / max(summary_tp + summary_fp, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": summary_tp,
        "fp": summary_fp,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "map50_95": round(float(np.mean(aps)), 4),
    }
