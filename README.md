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
- `notebooks/`
  - `colab_train.ipynb` — reproducible Colab Pro training & validation runner (`R0`/`R1`/`R2`) with Google Drive checkpoint persistence.
- `src/visdrone/` — installable Python library:
  - `data/` — `VisDroneConverter` (YOLO conversion + ignored-region JSON sidecars) and `split.py` (sequence-grouped splitting + overlap verification).
  - `training/` — config-faithful Ultralytics trainer logging git commit and split SHA-256 hashes.
  - `evaluation/` — detector validation (`det_metrics.py`, `evaluator.py`), traffic/MOT slices, and Markdown run comparison (`compare.py`).
  - `inference/` — SAHI tiled WBF/NMS inference (`tiling.py`) and video/VisDrone sequence inference (`video_runner.py`).
  - `utils/` — `paths.py`, `logging.py`, `reproducibility.py`, `visualization.py`.
- `scripts/` — thin CLI entry points:
  - `01_prepare_data.py` — convert `DET-train` (6,471), `DET-val` (548), & `DET-test-dev` (1,610), verify zero sequence leakage, save `splits/` & `ignored_regions/`.
  - `02_train.py` — train detector from YAML config.
  - `03_evaluate.py` — evaluate checkpoint on `val` or held-out `test_dev` (supports `--tiled`).
  - `04_video_inference.py` — run inference on videos or `VisDrone2019-VID-val/sequences`.
  - `05_compare_runs.py` — compare saved `metrics.json` evaluation reports side by side.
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

# Step 5: Generate demo video on VisDrone2019-VID-val (requires VID-val sequences under data/raw/VisDrone2019/)
.venv\Scripts\python.exe scripts\04_video_inference.py --video data\raw\VisDrone2019\VisDrone2019-VID-val\sequences\uav0000137_00458_v --weights runs\detect\yolov8s_20260224_1745502\weights\best.pt --conf 0.3 --imgsz 640
```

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
2. **Sprint 2 (Colab Pro + Local Eval):** Leak-free `640px` baseline, `1280px` SOTA detector training, COCO size-bucketed error analysis (`AP_S`/`AP_M`/`AP_L`), and SAHI tiled inference ablation.
3. **Sprint 3 (Local RTX 3060):** Deterministic ONNX export, C++17 TensorRT inference library (`FP32`/`FP16`/`INT8`) + `ctest`, latency and accuracy-parity benchmarking.
4. **Sprint 4 (Local):** C++17 Kalman/ByteTrack-style MOT with sparse optical-flow Camera Motion Compensation (CMC), quantitatively evaluated (`HOTA`/`MOTA`/`IDF1`/IDSW) on `VisDrone2019-VID-val`.

---

## References

- VisDrone 2019 Detection & MOT Benchmarks: http://aiskyeye.com/
- Ultralytics: https://github.com/ultralytics/ultralytics
