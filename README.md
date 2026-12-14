# VisDrone2019 Aerial Perception — Real-Time TensorRT Detection & Multi-Object Tracking

Real-time (`>= 30 FPS` on an NVIDIA RTX 3060 6 GB edge GPU) aerial perception pipeline for **UAV Multi-Object Tracking (MOT) and traffic flow analysis** on VisDrone2019. Python (`src/visdrone/`) handles dataset preparation, training, ONNX export, and detection/tracking evaluation; C++17 (`cpp/`) owns TensorRT 10.16 inference, ByteTrack association, and Sparse Optical-Flow Camera Motion Compensation (CMC).

---

## System Architecture & Pipeline Status

1. **Stage 1 — High-Resolution Aerial Detection (Complete):** Controlled `1280px` `YOLO26s` (NMS-free) vs. `YOLO11s` (NMS) training on full `VisDrone2019-DET-train` (`6,471` images), evaluated on overall COCO AP, size buckets (`AP_S`/`AP_M`/`AP_L`), and tracking-relevant slices (`Traffic`, `MOT-5`).
2. **Stage 2 — C++17 + TensorRT 10.16 Edge Runtime (Complete):** Static opset-17 ONNX export, standalone `visdrone_trt` C++17 library (`CMake` + `ctest`), `FP32`/`FP16`/`INT8` precision-parity benchmarking (`DET-val`), and locked post-freeze evaluation on `DET-test-dev`.
3. **Stage 3 — Aerial MOT + Optical-Flow CMC (Complete):** C++17 8-state Kalman + two-stage ByteTrack tracker paired with Shi-Tomasi / PyrLK / RANSAC Camera Motion Compensation (`visdrone_track_cli`), quantitatively evaluated (`HOTA`, `MOTA`, `IDF1`, `IDSW`, `Frag`, CMC on/off ablation) across all `7` `VisDrone2019-VID-val` sequences (`2,846` frames).

---

## Detection & Edge Runtime Benchmarks (`VisDrone2019-DET-val`, RTX 3060)

Evaluated uniformly on official `VisDrone2019-DET-val` (`548` images, `38,759` GT boxes, official VisDrone ignored-region FP masking, COCO 101-pt AP, `batch=1`, `conf=0.001`, `iou=0.7`, `max_det=500`, `warmup=10` on `NVIDIA GeForce RTX 3060 Laptop GPU`). The locked post-freeze evaluation on held-out `DET-test-dev` (`1,610` images, `0` sequence overlap) is reported immediately below.

| Model | Mode | imgsz | Engine MB | mAP@0.5 | mAP@0.5:0.95 | AP_S | Traffic mAP@0.5 | MOT-5 mAP@0.5 | Mean ms | p95 ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`R2` (`yolo26s` e2e)** | `trt-fp16` | 1280 | 23.01 | **56.09%** | **34.83%** | **26.37%** | **66.88%** | **67.71%** | **19.42** | **20.00** | **51.5** |
| `R2` (`yolo26s` e2e) | `trt-fp32` | 1280 | 46.05 | 56.12% | 34.84% | 26.39% | 66.90% | 67.74% | 36.13 | 39.96 | 27.7 |
| `R2` (`yolo26s` e2e) | `onnx-cuda` | 1280 | — | 56.14% | 34.84% | 26.39% | 66.94% | 67.75% | 66.09 | 70.02 | 15.1 |
| `R2` (`yolo26s`) | `pytorch` | 1280 | — | 53.67% | 33.44% | 24.58% | 63.80% | 64.27% | 39.67 | 47.75 | 25.2 |
| `R1` (`yolo11s`) | `trt-fp16` | 1280 | 22.35 | 52.82% | 32.70% | 24.31% | 63.45% | 63.62% | 23.12 | 27.82 | 43.3 |
| `R1` (`yolo11s`) | `pytorch` | 1280 | — | 53.17% | 33.04% | 24.53% | 63.83% | 64.04% | 40.78 | 46.02 | 24.5 |
| `R2` (`yolo26s`) | `tiled-wbf@640` | 1280 | — | 52.38% | 31.84% | 23.78% | 61.64% | 62.35% | 256.85 | 446.38 | 3.9 |
| `R1` (`yolo11s`) | `trt-int8` | 1280 | 12.96 | 41.16% | 24.14% | 16.04% | 51.58% | 51.11% | 21.61 | 26.31 | 46.3 |
| `R2` (`yolo26s` e2e) | `trt-int8` | 1280 | 13.44 | 40.45% | 23.94% | 16.47% | 50.83% | 51.78% | 17.42 | 18.44 | 57.4 |
| `R2` (`yolo26s` raw) | `trt-int8` | 1280 | 13.34 | 40.43% | 23.78% | 16.13% | 51.22% | 51.76% | 24.41 | 31.89 | 41.0 |
| `v1 baseline` (`yolov8s`) | `pytorch` | 640 | — | 23.48% | 13.09% | 6.76% | n/a | n/a | 28.45 | 39.00 | 35.1 |

- **Selected MOT Front-End (`R2` `yolo26s` e2e `trt-fp16`):** Achieves virtually lossless parity vs. ONNX FP32 (`-0.05` mAP@0.5, `-0.01` mAP@0.5:0.95) and TRT FP32 (`-0.03` mAP@0.5) at **51.5 FPS (`19.42 ms` mean: `5.79 ms` preprocess + `13.59 ms` inference + `0.04 ms` postprocess)** — `2.04×` faster than PyTorch (`25.2 FPS`) and leaving ~`13.9 ms` per frame inside a `30 FPS` (`33.3 ms`) MOT + CMC budget while leading on dense crowds (`pedestrian`/`people`) and `MOT-5` (`67.71%`).

### Held-Out `VisDrone2019-DET-test-dev` Result (Locked, 0 Sequence Overlap)

Single post-freeze evaluation of `r2_yolo26s_e2e_1280_fp16.engine` across all `1,610` unseen `DET-test-dev` images (`75,101` GT boxes: `50,836` small, `21,856` medium, `2,409` large; `0` sequence overlap with `DET-train`):

| Split | Images / GT | mAP@0.5 | mAP@0.5:0.95 | AP_S | AP_M | AP_L | Traffic mAP@0.5 | MOT-5 mAP@0.5 | F1@0.25 | Mean ms | p95 ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `DET-val` | 548 / 38,759 | 56.09% | 34.83% | 26.37% | 46.05% | 60.19% | 66.88% | 67.71% | 70.03% | 19.42 | 20.00 | 51.5 |
| **`DET-test-dev` (Locked)** | 1,610 / 75,101 | **45.70%** | **26.97%** | **16.90%** | **37.75%** | **49.62%** | **59.18%** | **59.10%** | **62.77%** | **20.26** | **24.33** | **49.4** |
| **Generalization Delta (`test-dev` − `val`)** | — | -10.39 pts | -7.86 pts | -9.47 pts | -8.30 pts | -10.57 pts | -7.70 pts | -8.61 pts | -7.26 pts | +0.84 ms | +4.33 ms | -2.1 |

- **Tracking-slice highlights on `DET-test-dev`:** `car` `82.81%`, `bus` `64.43%`, `truck` `52.44%`, `motor` `48.17%`, `van` `48.06%`, `pedestrian` `47.78%` AP@0.5 (`Traffic` `mAP@0.5:0.95 = 38.13%`, `F1@0.25 = 71.07%`), sustaining **49.4 FPS** (`pre=5.86 ms`, `infer=14.37 ms`, `post=0.03 ms`).

### Limitations & Recorded Failure Modes

- **Tiny & rare objects:** Small boxes (`<32² px`, `68.6%` of GT) remain the primary accuracy bottleneck (`AP_S = 26.37%` val / `16.90%` test-dev), alongside rare classes (`awning-tricycle`, `bicycle`) and fine-grained swaps (`van -> car`, `pedestrian <-> people`).
- **Naive PTQ INT8 (`EntropyCalibrator2`, 300 `DET-train` frames):** Collapsed accuracy across all three `1280px` graphs (`-11.8` to `-15.7` pts mAP@0.5) for only `+3–6 FPS` over FP16; viable INT8 here requires QAT or ModelOpt selective Q/DQ layer exclusion.
- **SAHI tiled inference (`640px`, `avg_tiles = 6.19`):** Boosted raw `Recall@0.5` (`70.15% -> 75.37%`) but reduced AP (`53.67% -> 52.38%`) from seam clipping and WBF score averaging at `3.9 FPS` — ruled out for real-time MOT.
- **v1 prototype failure mode (`runs/detect/yolov8s_20260224_1745502/`):** The earlier `640px` `yolov8s` baseline trained on a random 80/20 frame split of the `1,610`-image `DET-test-dev` subset (`99.1%` sequence overlap between train and val), inflating its recorded val mAP@0.5 to `36.35%`; on unseen `DET-val` it dropped to `23.48%` (`6.76%` `AP_S`).
- **Upstream `DET-val` overlap audit:** Official `VisDrone2019-DET-val` shares 24 flight sequences (`28 / 548 = 5.1%`) with `DET-train` (logged in `splits/split_manifest.json`); setting `data.use_external_val: false` switches to a strict 0-overlap sequence-grouped split. Held-out `DET-test-dev` has `0` overlap and was evaluated once post-freeze (`45.70%` mAP@0.5, `-10.39` pts vs. `DET-val`).

---

## Aerial Multi-Object Tracking & CMC Ablation (`VisDrone2019-VID-val`, RTX 3060)

Evaluated uniformly without video encoding via `visdrone_track_cli` (`r2_yolo26s_e2e_1280_fp16.engine`, `high_conf=0.50`, `low_conf=0.10`, `match_iou=0.30`, `second_match_iou=0.50`, `max_age=30`, `min_hits=3`, `cmc_max_width=640`, `max_corners=200`) across all `7` sequences (`2,846` frames) with VisDrone ignored-region FP masking:

### `mot_5` (Official VisDrone-MOT 5-Class: `pedestrian, car, van, truck, bus` — `72,690` GT)

| Variant | HOTA | MOTA | IDF1 | Precision | Recall | IDSW | Frag | DetA | AssA | Mean ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Without CMC** | 47.40% | 42.19% | 57.29% | **74.95%** | 65.06% | 820 | 1276 | 43.18% | 53.86% | **31.97** | **31.3** |
| **With CMC (`640px`, sequential)** | **52.02%** | **42.79%** | **64.98%** | 73.01% | **68.53%** | **300** | **1165** | **44.30%** | **62.91%** | 46.56 | 21.5 |
| **With CMC (`640px`, `std::async`)** | 51.95% | 42.76% | 64.85% | 72.99% | **68.53%** | 303 | 1167 | 44.29% | 62.75% | 38.95 | 25.7 |
| **Delta (Async CMC − Without)** | **+4.55 pts** | **+0.57 pts** | **+7.56 pts** | -1.96 pts | **+3.46 pts** | **-517 (-63.0%)** | **-109** | **+1.11 pts** | **+8.89 pts** | +6.98 ms | -5.6 |

### `traffic_vehicles` (`car, van, truck, bus, motor` — `52,311` GT) & `all_10` (`114,132` GT)

| Slice / Variant | HOTA | MOTA | IDF1 | Precision | Recall | IDSW | Frag | DetA | AssA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `traffic_vehicles` (Without CMC) | 46.29% | **32.52%** | 55.51% | **69.30%** | 59.73% | 391 | **659** | 38.81% | 57.07% |
| **`traffic_vehicles` (Async CMC)** | **50.46%** | 32.20% | **61.34%** | 67.27% | **63.37%** | **173** | 660 | **40.13%** | **65.30%** |
| `all_10` (Without CMC) | 43.21% | 35.56% | 52.45% | **71.70%** | 61.00% | 1548 | 2253 | 39.79% | 48.97% |
| **`all_10` (Async CMC)** | **47.74%** | **36.04%** | **59.60%** | 69.60% | **65.52%** | **984** | **2221** | **41.45%** | **57.06%** |

- **CMC & CPU/GPU overlap gains:** Sparse background optical flow + RANSAC partial-affine compensation (`640px` width, `200` corners) cut `mot_5` ID switches by **63.0%–63.4%**, lifted `AssA` by **+8.89–9.04 pts**, and raised `IDF1` by **+7.56–7.69 pts**. Clamping CMC width from un-capped `0.5×` to `640px` cut CMC cost **4.2×** (`35.14 -> 8.36 ms` mean; **7.8×** on 4K `uav0000268`), and overlapping CMC on a background `std::async` thread with TensorRT inference cut mean wall-clock frame time from `46.56 ms` (`21.5 FPS`) to **`38.95 ms` (`25.7 FPS`, median `p50 = 32.75 ms` / `30.5 FPS`)** at virtually identical `HOTA` (`-0.07 pts`) and even fewer `traffic_vehicles` IDSW (`173` vs. `176`).
- **Remaining bottlenecks:** Standard-resolution sequences clear 30 FPS with async CMC (`uav0000086`: **`37.7 FPS`**, `uav0000182`: **`35.1 FPS`**, `uav0000339`: **`31.6 FPS`**), while 978-frame high-res `uav0000268_05773_v` ran at `51.91 ms` (driven by `38.46 ms` sustained laptop TensorRT infer + OpenCV CPU resize contention inflating `pre` to `12.11 ms`) and remained detector-recall limited (`Recall=22.76%`, `36/48` ML tracks), capping aggregate `MOTA`.

---

## Quickstart & End-to-End Usage

### 1. Python Environment (`.venv` with `uv`)

```powershell
# Create repo-local Python 3.10 virtual environment
uv venv --python 3.10 .venv

# Install PyTorch with CUDA support (RTX 3060 / CUDA 12.4)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Editable package install with dev & ONNX export dependencies
uv pip install --python .venv\Scripts\python.exe -e ".[dev,export]"
```

On Google Colab Pro (or when raw VisDrone data lives outside the repo), set `VISDRONE_DATA_ROOT`:

```bash
export VISDRONE_DATA_ROOT="/content/drive/MyDrive/datasets/VisDrone2019"
```

### 2. Data Prep, Training, Evaluation & ONNX Export

```powershell
# Prepare full VisDrone2019-DET dataset & ignored-region metadata
.venv\Scripts\python.exe scripts\01_prepare_data.py --verify-samples 5

# Run CPU unit + dataset integrity tests
.venv\Scripts\pytest.exe -v -m "not integration"

# Train 1280px detector from explicit YAML config
.venv\Scripts\python.exe scripts\02_train.py --config configs\train\yolo26s_1280.yaml

# Evaluate PyTorch checkpoint on DET-val
.venv\Scripts\python.exe scripts\03_evaluate.py --weights <best.pt> --split val --imgsz 1280 --conf 0.001

# Export static opset-17 ONNX, generate INT8 calib list, and run ONNX CUDA parity eval
.venv\Scripts\python.exe scripts\06_export_onnx.py --weights <best.pt> --tag r2_yolo26s_e2e --nms-free --generate-calib --eval-val

# Compare all saved metrics.json reports side by side
.venv\Scripts\python.exe scripts\05_compare_runs.py --sort-by mAP50_95
```

### 3. C++17 + TensorRT 10.16 Build & Edge Inference

```powershell
# Configure, build (VS 2022 Release x64), and run C++ unit tests
cd cpp
cmake --preset win-release
cmake --build --preset win-release
ctest --preset win-release
cd ..

# Build FP16 TensorRT engine from ONNX and run DET-val inference
cpp\build\Release\visdrone_infer_cli.exe --onnx runs\detect\exports\r2_yolo26s_e2e_1280.onnx --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --precision fp16 --images-dir dataset\images\val --output-json runs\detect\exports\r2_yolo26s_e2e_1280_fp16_val_preds.json

# Score TensorRT JSON predictions through the canonical COCO/VisDrone evaluator
.venv\Scripts\python.exe scripts\07_eval_trt_predictions.py --predictions runs\detect\exports\r2_yolo26s_e2e_1280_fp16_val_preds.json --split val --tag r2_yolo26s_e2e_1280_val_trt_fp16

# Standalone single-frame TensorRT latency microbenchmark
cpp\build\Release\visdrone_benchmark_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --image <sample.jpg> --precision fp16 --warmup 20 --iters 100

# Run C++17 ByteTrack MOT + Optical-Flow CMC on VisDrone2019-VID-val & score ablation
cpp\build\Release\visdrone_track_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --input data\raw\VisDrone2019\VisDrone2019-VID-val\sequences --batch-sequences --output-dir runs\mot\vid_val_no_cmc --cmc off
cpp\build\Release\visdrone_track_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --input data\raw\VisDrone2019\VisDrone2019-VID-val\sequences --batch-sequences --output-dir runs\mot\vid_val_with_cmc_async --cmc on --cmc-max-width 640 --async-cmc on
.venv\Scripts\python.exe scripts\08_eval_mot.py --pred-dir runs\mot\vid_val_with_cmc_async --compare-dir runs\mot\vid_val_no_cmc --output-json runs\mot\vid_val_ablation_async.json
```

---

## Repository Layout

- `cpp/` — C++17 + TensorRT 10.16 + OpenCV 5.1 inference & MOT library (`visdrone_trt`, ByteTrack + Sparse Optical-Flow CMC), CLI runners (`visdrone_infer_cli`, `visdrone_benchmark_cli`, `visdrone_track_cli`), and `ctest` unit tests (`CMakeLists.txt`, `CMakePresets.json`).
- `src/visdrone/` — installable Python library (`data/`, `training/`, `evaluation/`, `inference/`, `utils/`) configured via `pyproject.toml`.
- `configs/` — `paths.yaml`, `visdrone.yaml` template, `train/` (`baseline_640.yaml`, `yolo11s_1280.yaml`, `yolo26s_1280.yaml`), `eval/default.yaml`, and `trt_mot.yaml`.
- `scripts/` — thin CLI entry points (`01_prepare_data.py` through `08_eval_mot.py`).
- `notebooks/` — reproducible Colab Pro training & validation runner (`colab_train.ipynb`).
- `tests/` — `pytest` unit, dataset-integrity, export, MOT metrics, and integration tests.
- `splits/` — deterministic split manifests (`det_train.txt`, `det_val.txt`, `det_test_dev.txt`, `split_manifest.json`).
- Governance & archives: `DECISIONS.md` (Architecture Decision Records), `AGENTS.md` (engineering rules), `.github/workflows/ci.yml`, `legacy/`, and `runs/detect/yolov8s_20260224_1745502/`.

---

## Future Engineering Improvements

- Move letterbox/HWC->NCHW preprocessing (`12.11 ms` under async CPU load) onto a fused CUDA kernel (avoiding OpenCV CPU resize contention with `std::async` optical-flow CMC) so `--cmc on` clears `>= 30 FPS` across 4K laptop workloads too, and evaluate on held-out `VisDrone2019-MOT-test-dev`.

## References

- VisDrone 2019 Detection & MOT Benchmarks: http://aiskyeye.com/
- Ultralytics: https://github.com/ultralytics/ultralytics
- NVIDIA TensorRT: https://developer.nvidia.com/tensorrt
