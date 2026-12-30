# Bethesda Cell Detection Pipeline

*Pipeline optimasi multi-tahap (YOLO + U-Net ensemble dan post-processing tiga tahap) untuk deteksi sel Bethesda pada citra sitologi Pap smear.*

[![Reproduce](https://github.com/RnPrayoga/bethesda-cell-detection-pipeline/actions/workflows/reproduce.yml/badge.svg)](https://github.com/RnPrayoga/bethesda-cell-detection-pipeline/actions/workflows/reproduce.yml)

Proyek riset reproduksibel untuk workshop *Reproducible Research* (CBIO7501).  
Penulis: Raden Nimi Prayoga Eka Satria (ORCID [0009-0009-0518-1860](https://orcid.org/0009-0009-0518-1860))

## Tentang project ini

Repositori ini mengimplementasikan dan memverifikasi secara reproduksibel alur **ensemble dua tahap** dan **optimasi post-processing tiga tahap** dari Amster & Polotto (2026) untuk deteksi sel Bethesda (RIVA Cytology Challenge Track B):

1. **Ensemble Tahap 1 (YOLO Ensemble):** menggabungkan prediksi `YOLOv8n 20x20` dan `YOLOv8n 50x50` berbasis kedekatan centroid Euclidean (`≤ 12 px`; ambang deteksi tunggal `conf ≥ 0.35`).
2. **Ensemble Tahap 2 (Final Ensemble):** menggabungkan YOLO Ensemble dengan keluaran regresi heatmap `U-Net ResNet34` (`≤ 12 px`; ambang deteksi tunggal `0.0`).
3. **Post-Processing Tiga Tahap:**
   - **Permissive NMS (`IoU > 0.75`):** membuang duplikat sambil mempertahankan sel berdempetan dan memaksimalkan `mAP50-95`.
   - **Spatial Density Filtering (`grid 4x4`):** ambang `0.1` pada kuadran padat (`≥ 30` deteksi) dan `0.001` pada kuadran renggang (`< 30` deteksi).
   - **Binary Classification Refinement:** menyaring kandidat ber-confidence rendah (`< 0.01`) memakai ambang klasifikasi biner `0.05`.

*Ringkasan hasil validasi RIVA (Tabel 1 Amster & Polotto, 2026 — 131 patch `1024x1024`):*

| Model / Tahap | TP | FP | Recall | Precision | F1 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n 20x20 | 2654 | 30472 | 0.9896 | 0.0801 | 0.1482 | 0.5966 |
| YOLOv8n 50x50 | 2665 | 37398 | 0.9937 | 0.0665 | 0.1247 | 0.6059 |
| YOLO ensemble | 2647 | 19403 | 0.9870 | 0.1200 | 0.2141 | 0.6153 |
| U-Net | 2141 | 944 | 0.7983 | 0.6940 | 0.7425 | 0.5494 |
| **Final prediction** | **2544** | **11410** | **0.9485** | **0.1823** | **0.3058** | **0.6232** |

Tabel ablasi lengkap, kurva *trade-off* confidence threshold (reproduksi pola Fig. 3), dan versi perangkat lunak tersedia pada laporan `reports/bethesda-report.html` setelah menjalankan `pixi run reproduce`.

## Publikasi terkait

Repositori ini mereproduksi pipeline dari:
- Amster M, Polotto CM (2026). *A Multi-Stage Optimization Pipeline for Bethesda Cell Detection in Pap Smear Cytology*. arXiv:2604.13939v1 (`github.com/martinamster/riva-trackb`).
- Perez Bianchi P, et al. (2025). *RIVA: An image dataset of conventional Pap smear cytology with multiple independent annotations*. *Scientific Data*.

## Isi repository

| Path | Isi |
| --- | --- |
| `config/config.yaml` | Konfigurasi terpusat (dual-mode `benchmark` / `riva`, hyperparameter ensemble, post-processing, evaluasi) |
| `pixi.toml`, `pixi.lock` | Lingkungan perangkat lunak terkunci (`linux-64`, `osx-arm64`, `osx-64`, `win-64`) |
| `src/bethesda_pipeline/core.py` | Implementasi centroid ensemble, permissive NMS, spatial density filter, binary classifier filter, dan evaluator `mAP50-95` |
| `scripts/download_data.py` | Generator data benchmark deterministik (stdlib Python), kunci *read-only* (`chmod a-w`), dan verifikasi SHA-256 (`--verify-only`) |
| `scripts/run_pipeline.py` | Menjalankan ensemble, 3 tahap post-processing, studi ablasi, dan sweep confidence threshold |
| `scripts/self_test.py` | 5 asersi unit test fungsi inti |
| `reports/bethesda-report.qmd` | Sumber laporan literate Quarto (semua angka dan grafik dihitung saat render) |
| `data/metrics/` | Tabel agregat validasi RIVA (Tabel 1 jurnal) |
| `metadata/` | `sources.tsv`, `README.md`, `data-dictionary.md`, `checksums.sha256` |
| `data/raw/`, `data/processed/`, `results/` | Dibuat otomatis oleh pipeline, tidak masuk Git |
| `.github/workflows/reproduce.yml` | Alur CI GitHub Actions untuk uji reproduksi otomatis dari clean clone |

## Hardware & Waktu Eksekusi

- **Reproduce (`pixi run reproduce`):** CPU standar (minimum 2 core, RAM 4 GB, disk ~2 GB untuk lingkungan Pixi), tanpa GPU. Dites di WSL2 Ubuntu dan GitHub Actions (`ubuntu-latest`), selesai dalam **< 1 menit** setelah lingkungan terpasang.
- **Training model dari nol (opsional, di luar CI):** Memerlukan GPU (pada paper asli menggunakan Kaggle Notebooks dual NVIDIA Tesla T4 2×16 GB VRAM untuk melatih YOLOv8n, U-Net ResNet34, dan EfficientNet-B0 pada 828 patch latih RIVA).

## Cara reproduce

Membutuhkan [Pixi](https://pixi.sh/) dan Git:

```bash
git clone https://github.com/RnPrayoga/bethesda-cell-detection-pipeline.git
cd bethesda-cell-detection-pipeline
pixi install --locked
pixi run reproduce
```

Daftar task yang tersedia di `pixi.toml`:

| Task | Fungsi |
| --- | --- |
| `pixi run self-test` | Menjalankan 5 unit test fungsi inti (`centroid_ensemble`, `permissive_nms`, `spatial_density_filter`, `binary_classifier_filter`, IoU) |
| `pixi run download` | Membangun data benchmark deterministik (*read-only*) dan memverifikasi SHA-256 |
| `pixi run pipeline` | Menjalankan seluruh tahap ensemble, post-processing, ablasi, dan confidence sweep |
| `pixi run report` | Merender `reports/bethesda-report.qmd` menjadi HTML mandiri |
| `pixi run lint-citation` | Memvalidasi metadata `CITATION.cff` |
| `pixi run reproduce` | Menjalankan `self-test` + `download` + `pipeline` + `report` secara berurutan |

### Running with Docker

You can also reproduce the full pipeline inside an isolated container built directly from `pixi.lock`:

```bash
docker build -t bethesda-pipeline:1.0.0 .
docker run --rm bethesda-pipeline:1.0.0

## Output

Menjalankan `pixi run reproduce` menghasilkan berkas berikut (semuanya ter-gitignore agar `git status` tetap bersih):
- `data/raw/*.csv` — 4 berkas benchmark deterministik (*read-only*, terverifikasi `metadata/checksums.sha256`)
- `data/processed/yolo_ensemble.csv` & `data/processed/final_predictions.csv` — tabel deteksi hasil ensemble dan post-processing
- `results/benchmark_ablation.csv` — metrik TP, FP, Recall, Precision, F1, dan mAP50-95 per tahap
- `results/confidence_sweep.csv` — kurva *trade-off* metrik pada berbagai confidence threshold
- `results/paper_table1_summary.csv` — ringkasan perbandingan Tabel 1 jurnal dan persentase reduksi FP
- `results/pipeline_summary.json` — ringkasan eksekusi, puncak F1, dan durasi komputasi
- `reports/bethesda-report.html` — laporan HTML mandiri (`embed-resources: true`)

## Peta Verifikasi

| Klaim | Bukti | Cara periksa |
| --- | --- | --- |
| Integritas & imutabilitas data mentah | `metadata/checksums.sha256` | `sha256sum -c metadata/checksums.sha256` & `pixi run python scripts/download_data.py --verify-only` |
| Kebenaran logika ensemble & 3 tahap post-processing | `src/bethesda_pipeline/core.py`, `scripts/self_test.py` | `pixi run self-test` |
| Studi ablasi & trade-off confidence threshold | `results/benchmark_ablation.csv`, `results/confidence_sweep.csv` | `pixi run pipeline` |
| Ringkasan validasi RIVA (Tabel 1 Amster & Polotto, 2026) | `data/metrics/paper_table1_validation.csv` | Bandingkan dengan Tabel 1 arXiv:2604.13939v1 |
| Laporan dinamis tanpa angka hardcode | `reports/bethesda-report.qmd` | `pixi run reproduce` → buka `reports/bethesda-report.html` |
| Validitas metadata sitasi & ORCID | `CITATION.cff` | `pixi run lint-citation` |

## Ketersediaan Data

Dataset asli RIVA (959 patch Pap smear `1024x1024`, Perez Bianchi et al., 2025) dipublikasikan terpisah pada *Scientific Data* dan tidak didistribusikan ulang dalam repositori ini. Untuk menjamin reproduksibilitas komputasional penuh di CPU/CI tanpa login maupun GPU:
1. Mode default (`mode: "benchmark"` di `config/config.yaml`) membangkitkan data deteksi benchmark deterministik (`scripts/download_data.py`) yang dikunci *read-only* dan diverifikasi terhadap `metadata/checksums.sha256`. Data benchmark ini **memverifikasi eksekusi penuh pipeline dan skema**, bukan menggantikan angka empiris dataset RIVA asli.
2. Pengguna yang memiliki hasil prediksi RIVA lokal dapat menempatkan berkas CSV dengan skema sesuai `metadata/data-dictionary.md` di `data/raw/` dan mengganti `mode: "riva"` pada `config/config.yaml`.
3. Seluruh keluaran turunan dan laporan HTML dibangun ulang dari awal melalui `pixi run reproduce`.

## Lisensi

- **Kode sumber** (`src/`, `scripts/`, `config/`, `reports/bethesda-report.qmd`): [MIT License](LICENSE).
- **Teks dokumentasi & laporan** (`README.md`, `metadata/`, laporan): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Dataset RIVA asli:** mengikuti lisensi penerbit aslinya (Perez Bianchi et al., 2025; tidak disimpan dalam repositori ini).

## Cara cite

Gunakan tombol **Cite this repository** di GitHub atau berkas `CITATION.cff` (ORCID: [0009-0009-0518-1860](https://orcid.org/0009-0009-0518-1860)).

## Kontak

Raden Nimi Prayoga Eka Satria. Pertanyaan, saran, atau laporan kendala reproduksi dapat disampaikan melalui [GitHub Issues](https://github.com/RnPrayoga/bethesda-cell-detection-pipeline/issues).
