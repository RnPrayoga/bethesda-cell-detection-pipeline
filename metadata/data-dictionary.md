# Data Dictionary

## 1. Raw Benchmark Detection Files (`data/raw/`, read-only & gitignored)
- `val_ground_truth.csv`: Standardized 100x100 px ground-truth cell nuclei annotations across 131 synthetic validation patches (`1024x1024` px).
  - `image_id`: Patch identifier (`val_000` .. `val_130`)
  - `xc`, `yc`: Nucleus center coordinates in pixels (`[50, 974]`)
  - `w`, `h`: Standardized bounding-box dimensions (`100`, `100`)
- `pred_yolov8n_20x20.csv`, `pred_yolov8n_50x50.csv`, `pred_unet_resnet34.csv`: Per-model candidate detections before ensembling.
  - `image_id`, `xc`, `yc`, `w`, `h`: Predicted bounding box standardized to `100x100` px
  - `confidence`: Model detection confidence score in `[0.0, 1.0]`
  - `clf_score`: Simulated EfficientNet-B0 binary cell probability in `[0.0, 1.0]` for low-confidence refinement

## 2. Published Validation Metrics (`data/metrics/paper_table1_validation.csv`)
Aggregate validation-set metrics reported in Table 1 of Amster & Polotto (2026) on the RIVA validation split:
- `model`: Model or pipeline stage (`YOLOv8n 20x20`, `YOLOv8n 50x50`, `YOLO ensemble`, `U-Net`, `Final prediction`)
- `tp`, `fp`: True Positives and False Positives
- `recall`, `precision`, `f1`, `map50_95`: Standard object detection evaluation metrics
