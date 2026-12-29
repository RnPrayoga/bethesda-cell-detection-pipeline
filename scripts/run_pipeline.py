#!/usr/bin/env python3
"""Run the multi-stage Bethesda ensemble, 3-step optimization, ablation, and confidence sweep."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bethesda_pipeline.core import (
    binary_classifier_filter,
    centroid_ensemble,
    evaluate_predictions,
    permissive_nms,
    spatial_density_filter,
)


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())

    gt_df = pd.read_csv(ROOT / cfg["paths"]["raw_gt"])
    y20_df = pd.read_csv(ROOT / cfg["paths"]["raw_yolo20"])
    y50_df = pd.read_csv(ROOT / cfg["paths"]["raw_yolo50"])
    unet_df = pd.read_csv(ROOT / cfg["paths"]["raw_unet"])

    ens_cfg = cfg["ensemble"]
    pp_cfg = cfg["postprocessing"]
    img_cfg = cfg["image"]
    ev_cfg = cfg["evaluation"]

    # Stage 1 & 2: Ensembling
    yolo_ens = centroid_ensemble(
        y20_df,
        y50_df,
        distance_px=ens_cfg["yolo_distance_px"],
        single_conf_threshold=ens_cfg["yolo_single_conf"],
        box_size=img_cfg["standard_box_size"],
    )
    final_ens = centroid_ensemble(
        yolo_ens,
        unet_df,
        distance_px=ens_cfg["final_distance_px"],
        single_conf_threshold=ens_cfg["final_single_conf"],
        box_size=img_cfg["standard_box_size"],
    )

    # 3-Stage Post-Processing Optimization
    after_nms = permissive_nms(final_ens, iou_threshold=pp_cfg["nms_iou_threshold"])
    after_density = spatial_density_filter(
        after_nms,
        image_width=img_cfg["width"],
        image_height=img_cfg["height"],
        grid_size=pp_cfg["grid_size"],
        dense_count_threshold=pp_cfg["dense_count_threshold"],
        dense_conf_threshold=pp_cfg["dense_conf_threshold"],
        sparse_conf_threshold=pp_cfg["sparse_conf_threshold"],
    )
    final_pred = binary_classifier_filter(
        after_density,
        trigger_conf=pp_cfg["clf_trigger_conf"],
        binary_threshold=pp_cfg["clf_binary_threshold"],
    )

    proc_dir = ROOT / cfg["paths"]["processed_dir"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    yolo_ens.to_csv(proc_dir / "yolo_ensemble.csv", index=False)
    final_pred.to_csv(proc_dir / "final_predictions.csv", index=False)

    # Evaluate every stage (Ablation Study)
    stages = [
        ("YOLOv8n 20x20", y20_df),
        ("YOLOv8n 50x50", y50_df),
        ("YOLO ensemble", yolo_ens),
        ("U-Net", unet_df),
        ("Final ensemble (raw)", final_ens),
        ("+ Step 1: Permissive NMS", after_nms),
        ("+ Step 2: Density filtering", after_density),
        ("Final prediction (+ Binary clf)", final_pred),
    ]
    ablation_rows = []
    for name, df_stage in stages:
        m = evaluate_predictions(
            df_stage,
            gt_df,
            eval_iou_threshold=ev_cfg["eval_iou_threshold"],
            map_iou_thresholds=ev_cfg["map_iou_thresholds"],
        )
        ablation_rows.append({"stage": name, "n_detections": len(df_stage), **m})
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(res_dir / "benchmark_ablation.csv", index=False)

    # Confidence threshold sweep (reproduces Fig. 3 precision-recall-F1-mAP trade-off)
    sweep_rows = []
    for thr in ev_cfg["sweep_thresholds"]:
        sub = final_pred[final_pred["confidence"] >= thr]
        m = evaluate_predictions(
            sub,
            gt_df,
            eval_iou_threshold=ev_cfg["eval_iou_threshold"],
            map_iou_thresholds=ev_cfg["map_iou_thresholds"],
        )
        sweep_rows.append({"confidence_threshold": thr, "n_detections": len(sub), **m})
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(res_dir / "confidence_sweep.csv", index=False)

    # Paper Table 1 derived summary (FP reduction & gains)
    paper_df = pd.read_csv(ROOT / cfg["paths"]["paper_table1"])
    base_fp = float(paper_df.loc[paper_df["model"] == "YOLOv8n 50x50", "fp"].iloc[0])
    paper_df["fp_reduction_vs_y50_pct"] = ((base_fp - paper_df["fp"]) / base_fp * 100.0).round(2)
    paper_df.to_csv(res_dir / "paper_table1_summary.csv", index=False)

    best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    runtime_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "mode": cfg["project"]["mode"],
        "n_images": int(gt_df["image_id"].nunique()),
        "n_ground_truth": int(len(gt_df)),
        "final_detections": int(len(final_pred)),
        "final_metrics": ablation_rows[-1],
        "peak_f1_threshold": float(best_f1_row["confidence_threshold"]),
        "peak_f1_score": float(best_f1_row["f1"]),
        "runtime_sec": runtime_sec,
    }
    (res_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Pipeline completed in {runtime_sec} s | Final mAP50-95={summary['final_metrics']['map50_95']} | Peak F1={summary['peak_f1_score']} @ conf={summary['peak_f1_threshold']}")


if __name__ == "__main__":
    main()
