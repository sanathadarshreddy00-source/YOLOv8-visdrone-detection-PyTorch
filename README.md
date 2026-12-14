# YOLOv8 / VisDrone2019 — Aerial Object Detection, TensorRT & MOT

Reproducible aerial perception pipeline for the **VisDrone2019** dataset: leak-free sequence-grouped dataset preparation, config-faithful PyTorch/Ultralytics training (local & Google Colab Pro), and an upcoming C++17 TensorRT + Camera-Motion-Compensated MOT edge stack.

---

## Quickstart (Local `.venv` with `uv`)

```powershell
# 1. Create repo-local Python 3.10 virtual environment
uv venv --python 3.10 .venv

# 2. Install PyTorch with CUDA support (RTX 3060 / CUDA 12.4)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Editable package install with dev tools (pytest, ruff)
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

On Google Colab Pro (or when the raw dataset lives elsewhere), point `VISDRONE_DATA_ROOT` to your `VisDrone2019` folder before running scripts:

```bash
export VISDRONE_DATA_ROOT="/content/drive/MyDrive/datasets/VisDrone2019"
```

---

## Project Structure

- `AGENTS.md` — strict agent engineering, git, and verification rules.
- `DECISIONS.md` — Architecture Decision Records (ADRs) and project context.
- `.editorconfig` & `.github/workflows/ci.yml` — formatting rules and CPU lint/test CI.
- `pyproject.toml` — `src`-layout package metadata (`visdrone`), `pytest`, and `ruff` configuration.
- `configs/`
  - `paths.yaml` — canonical dataset and output paths (`data/raw/VisDrone2019/`, `dataset/`, `splits/`).
  - `visdrone.yaml` — path-relative Ultralytics dataset template (materialized to `configs/visdrone_runtime.yaml` at runtime).
  - `train/` — explicit training configs (`baseline_640.yaml`, `yolo11s_1280.yaml`, `yolo26s_1280.yaml`, no silent `optimizer="auto"` overrides).
  - `eval/default.yaml` — evaluation, operating-point confidence, and visualization settings.
  - `trt_mot.yaml` — ONNX export, `DET-train` INT8 calibration, TensorRT, and tracker/CMC settings.
- `notebooks/`
  - `colab_train.ipynb` — reproducible Colab Pro training & validation runner (`R0`/`R1`/`R2`) with Google Drive checkpoint persistence.
- `src/visdrone/` — installable Python library:
  - `data/` — `VisDroneConverter` (YOLO conversion + ignored-region JSON sidecars) and `split.py` (sequence-grouped splitting + overlap verification).
  - `training/` — config-faithful Ultralytics trainer logging git commit and split SHA-256 hashes.
  - `evaluation/` — detector validation (`det_metrics.py`, `evaluator.py`), traffic/MOT slices, and Markdown run comparison (`compare.py`).
  - `inference/` — SAHI tiled WBF/NMS inference (`tiling.py`), ONNX export & parity checks (`export.py`), and video/VisDrone sequence inference (`video_runner.py`).
  - `utils/` — `paths.py`, `logging.py`, `reproducibility.py`, `visualization.py`.
- `scripts/` — thin CLI entry points:
  - `01_prepare_data.py` — convert `DET-train` (6,471), `DET-val` (548), & `DET-test-dev` (1,610), verify zero sequence leakage, save `splits/` & `ignored_regions/`.
  - `02_train.py` — train detector from YAML config.
  - `03_evaluate.py` — evaluate checkpoint on `val` or held-out `test_dev` (supports `--tiled`).
  - `04_video_inference.py` — run inference on videos or `VisDrone2019-VID-val/sequences`.
  - `05_compare_runs.py` — compare saved `metrics.json` evaluation reports side by side.
  - `06_export_onnx.py` — export checkpoints to static ONNX, sample INT8 calibration list, and evaluate ONNX Runtime parity.
- `tests/` — `pytest` unit, dataset-integrity, and Ultralytics integration tests.
- `splits/` — deterministic split lists (`det_train.txt`, `det_val.txt`, `det_test_dev.txt`, `split_manifest.json`). Note: the official `VisDrone2019-DET` benchmark split (`6,471` train / `548` val / `1,610` test-dev) has **0** sequence overlap on held-out `test_dev` and logs the upstream 24-sequence (`28 / 548 = 5.1%`) `DET-train` vs. `DET-val` overlap in `split_manifest.json`; setting `data.use_external_val: false` switches to a strict 0-overlap sequence-grouped split of `DET-train`.
- `tools/` — path smoke-check utility (`check_paths.py`).
- `legacy/` — archived pre-upgrade notes, leaked v1 split lists, and legacy configs.
- `runs/detect/yolov8s_20260224_1745502/` — canonical v1 baseline checkpoint and logs (preserved untouched).

---

## Pipeline Usage

```powershell
# Step 1: Prepare full VisDrone2019-DET dataset (official 6,471/548/1,610 split; 0 test-dev overlap)
.venv\Scripts\python.exe scripts\01_prepare_data.py --verify-samples 5

# Optional: strict 0-overlap 85/15 sequence-grouped split of DET-train instead of official DET-val
# Set data.use_external_val: false in configs/train/baseline_640.yaml before running 01_prepare_data.py

# Step 2: Run unit + dataset integrity tests
.venv\Scripts\pytest.exe -v -m "not integration"

# Step 3: Train leak-free 640px baseline
.venv\Scripts\python.exe scripts\02_train.py --config configs\train\baseline_640.yaml

# Step 4: Evaluate on unseen validation split (or --split test_dev for final reporting)
.venv\Scripts\python.exe scripts\03_evaluate.py --weights runs\detect\yolov8s_20260224_1745502\weights\best.pt --split val --conf 0.001

# Step 5: Compare saved evaluation reports side by side
.venv\Scripts\python.exe scripts\05_compare_runs.py --sort-by mAP50_95

# Step 6: Generate demo video on VisDrone2019-VID-val (requires VID-val sequences under data/raw/VisDrone2019/)
.venv\Scripts\python.exe scripts\04_video_inference.py --video data\raw\VisDrone2019\VisDrone2019-VID-val\sequences\uav0000137_00458_v --weights runs\detect\yolov8s_20260224_1745502\weights\best.pt --conf 0.3 --imgsz 640
```

---

## Sprint 2 Benchmarks (VisDrone2019-DET-val, RTX 3060)

Controlled comparison (`6,471` `DET-train` images, `seed=42`, `SGD`, `nbs=64`) evaluated uniformly on official `DET-val` (`548` images, `38,759` GT boxes, ignored-masked COCO 101-pt, `batch=1` on `NVIDIA GeForce RTX 3060 Laptop GPU`):

| Run | Mode | imgsz | mAP@0.5 | mAP@0.5:0.95 | AP_S | Traffic mAP@0.5 | MOT-5 mAP@0.5 | F1@0.25 | Mean ms | p95 ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **R2 (`yolo26s`, NMS-free)** | native | 1280 | **53.67%** | **33.44%** | **24.58%** | 63.80% | **64.27%** | **70.97%** | **39.67** | 47.75 | **25.2** |
| **R1 (`yolo11s`, NMS)** | native | 1280 | 53.17% | 33.04% | 24.53% | **63.83%** | 64.04% | 70.49% | 40.78 | **46.02** | 24.5 |
| **R2 (`yolo26s`)** | tiled-wbf@640 | 1280 | 52.38% | 31.84% | 23.78% | 61.64% | 62.35% | 66.50% | 256.85 | 446.38 | 3.9 |
| **v1 baseline (`yolov8s`)** | native | 640 | 23.48% | 13.09% | 6.76% | n/a | n/a | n/a | 28.45 | 39.00 | 35.1 |

- **Controlled parity (`R1` vs. `R2`):** Both 1280px runs trained identically on Colab Pro L4 (`R1` best epoch `57`/`82`, `R2` best epoch `54`/`79`), isolating NMS (`yolo11s`) vs. NMS-free end-to-end (`yolo26s`). `R2` leads on dense crowd classes (`pedestrian`/`people`), low-threshold recovery (`F1@0.10 = 65.44%` vs. `63.98%`), and RTX 3060 mean latency (`25.2 FPS` vs. `24.5 FPS`); both checkpoints advance to Sprint 3 TensorRT precision/latency parity (`FP32`/`FP16`/`INT8`).
- **Native `1280px` vs. tiled WBF (`avg_tiles = 6.19`):** Tiling boosted raw `Recall@0.5` (`70.15% -> 75.37%`, `Traffic 75.61% -> 80.20%`) but reduced AP (`53.67% -> 52.38%`) and `F1@0.25` (`70.97% -> 66.50%`) due to seam-clipped partial objects and cluster score averaging, at `3.9 FPS`—so native `1280px` is retained for real-time MOT.
- **Remaining bottlenecks & split integrity:** Small objects (`AP_S = 24.58%` across 68.6% of GT), rare classes (`awning-tricycle` 17.44%, `bicycle` 35.46% AP@0.5), and fine-grained swaps (`van -> car`, `pedestrian <-> people`). Held-out `DET-test-dev` (`0` sequence overlap) remains strictly untouched until Sprint 3/4 final reporting.

---

## Historical Baseline (v1) & Audit Notes

The original baseline run (`runs/detect/yolov8s_20260224_1745502/weights/best.pt`) is preserved for reference:

- **Config:** `yolov8s.pt`, `imgsz=640`, `batch=4`, `epochs=100`, `seed=42` (`optimizer=auto` -> AdamW)
- **Recorded validation metrics (`conf=0.001`):**
  - mAP@0.5: **36.35%** | mAP@0.5:0.95: **21.21%** | Precision: **47.10%** | Recall: **36.35%**
- **Per-class mAP@0.5:** `car` 73.78%, `bus` 66.97%, `truck` 56.66%, `van` 42.95%, `awning-tricycle` 29.25%, `motor` 27.14%, `pedestrian` 21.76%, `tricycle` 20.58%, `people` 13.75%, `bicycle` 10.69%.
- **Example demo output:** `runs/detect/videos/demo_20260224_224656/uav0000137_00458_v.mp4` (233 frames).

> [!WARNING]
> **Methodological Caveats Found During Repo Audit:**
> 1. The v1 baseline trained on a random 80/20 split (`1,288` train / `322` val) of the **1,610-image `DET-test-dev` subset** (`legacy/splits_v1_leaked/`), leaving all `6,471` images of `VisDrone2019-DET-train` unused.
> 2. Because v1 split frames randomly rather than by flight sequence, **319 / 322 validation images (99.1%)** shared sequence prefixes with training frames (`37` of `40` val sequences overlapped with train), inflating the `36.35%` validation score.
> 3. Inference latency/FPS and COCO size-bucketed metrics (`AP_S`, `AP_M`, `AP_L`) were not measured in v1.

---

## Upgrade Roadmap

1. **Sprint 1 (Complete):** Package (`src/visdrone/`, `pyproject.toml`), bug fixes, ignored-region preservation, full `6,471`-image `DET-train` sequence-grouped split + `1,610`-image held-out `DET-test-dev`, and `pytest` suite.
2. **Sprint 2 (Complete):** Granular COCO size-bucketed & traffic-slice evaluator, controlled `1280px` `R1` (`yolo11s`) vs. `R2` (`yolo26s`) Colab Pro training + local RTX 3060 benchmarks, and SAHI tiled WBF/NMS ablation.
3. **Sprint 3 (Local RTX 3060):** Deterministic ONNX export, C++17 TensorRT inference library (`FP32`/`FP16`/`INT8`) + `ctest`, latency and accuracy-parity benchmarking.
4. **Sprint 4 (Local):** C++17 Kalman/ByteTrack-style MOT with sparse optical-flow Camera Motion Compensation (CMC), quantitatively evaluated (`HOTA`/`MOTA`/`IDF1`/IDSW) on `VisDrone2019-VID-val`.

---

## References

- VisDrone 2019 Detection & MOT Benchmarks: http://aiskyeye.com/
- Ultralytics: https://github.com/ultralytics/ultralytics
