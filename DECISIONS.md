# Architecture & Engineering Decisions (`DECISIONS.md`)

Single source of truth for project development context, historical baselines, and architectural trade-offs. Update this log whenever a milestone changes data policy, training strategy, runtime layout, or deployment boundaries.

---

## D-001 (2026-02 → 2026-12): Pivot from Custom YOLOv4 to Ultralytics & v1 Baseline Audit

- **Context:** Twelve early custom PyTorch YOLOv4 runs failed (0% mAP due to 10x box lambda mismatch and low objectness confidence vs. a 7.23% mAP@0.5 MATLAB baseline). Switching to Ultralytics YOLOv8s produced canonical run `runs/detect/yolov8s_20260224_1745502/` (`36.35%` mAP@0.5, `21.21%` mAP@0.5:0.95, `47.10%` P, `36.35%` R at `imgsz=640`, `conf=0.001`).
- **Audit Findings (2026-12-08):**
  1. The v1 run trained on a random 80/20 split (`1,288` train / `322` val) of the `1,610`-image `VisDrone2019-DET-test-dev` subset (`legacy/splits_v1_leaked/`), leaving all `6,471` `DET-train` images unused.
  2. Random frame splitting leaked **319 / 322 val images (99.1%)** from sequences present in train (`37/40` val sequences overlapped).
  3. `optimizer="auto"` silently overrode `configs/experiment_config.yaml` SGD settings with AdamW (`lr0 ≈ 0.000714`), `scripts/06_video_inference.py` defaulted to `imgsz=384`, and neither FPS nor `AP_S/AP_M/AP_L` were recorded.
- **Decision:** Preserve `runs/detect/yolov8s_20260224_1745502/` and `legacy/` untouched as the historical v1 reference, document all caveats transparently in `README.md`, and rebuild on clean data and modular engineering standards.

## D-002 (2026-12): Hybrid Compute & Python/C++17 Language Boundary

- **Context:** Local hardware is a Windows laptop with an RTX 3060 (6 GB VRAM), which bottlenecks `1280px` detector training, while edge deployment and robotics perception skills require C++17 + TensorRT + MOT rigor.
- **Decision:**
  - **Google Colab Pro (Python `src/visdrone/`):** Heavy `1280px` detector training on full `VisDrone2019-DET`.
  - **Local RTX 3060 (Python + C++17 `cpp/`):** Data preparation, COCO/MOT evaluation, SAHI tiling ablation, ONNX export, TensorRT FP32/FP16/INT8 engine building/benchmarking, and C++17 Kalman/ByteTrack MOT with sparse optical-flow Camera Motion Compensation (CMC).

## D-003 (2026-12): `src`-Layout Packaging, Runtime YAML & `uv` `.venv`

- **Context:** Legacy conda `cv310` did not exist on the machine, scripts depended on `sys.path.insert` hacks and CWD-relative paths, and `configs/visdrone.yaml` hardcoded `E:\Projects\...`. Ultralytics can also misresolve relative `path:` entries against its global `datasets_dir` setting.
- **Decision:**
  1. Adopt `pyproject.toml` (`src`-layout `visdrone` package) installed into a repo-local Python 3.10 `.venv` via `uv` (`torch==2.6.0+cu124`, `ultralytics`, `pytest`, `ruff`).
  2. Centralize all path resolution in `visdrone.utils.paths` with `VISDRONE_DATA_ROOT` override support for Colab Pro.
  3. Keep `configs/visdrone.yaml` path-relative and materialize an absolute-path gitignored `configs/visdrone_runtime.yaml` at train/eval time via `write_ultralytics_data_yaml()`.

## D-004 (2026-12): Official `VisDrone2019-DET` Split Policy & Overlap Auditing

- **Context:** After removing the old external dataset copy, official `VisDrone2019-DET-{train,val,test-dev}` archives were downloaded into `data/raw/VisDrone2019/` (`6,471` / `548` / `1,610` matched pairs) and hardlinked into `dataset/` (`8,629` NTFS hardlinks, zero extra disk duplication). Automated checks in `verify_split_integrity()` revealed that the **official** `DET-train` (`208` sequences) and `DET-val` (`76` sequences) share `24` sequence prefixes affecting `28 / 548 (5.1%)` val images, whereas `DET-test-dev` (`61` sequences, `1,610` images) has **0** overlap with both.
- **Decision:** Use the official benchmark split (`use_external_val: true`: `6,471` train / `548` val / `1,610` test-dev) for literature comparability while enforcing **0 file overlap everywhere** and **0 sequence overlap on held-out `test_dev`**, and explicitly logging the 24-sequence `train__val` overlap in `splits/split_manifest.json`. Keep `use_external_val: false` (deterministic sequence-grouped splitting) supported and tested.

## D-005 (2026-12): Ignored-Region Sidecars & Config-Faithful Training

- **Context:** VisDrone marks dense/ambiguous regions (`class_id == 0` or `score == 0`) as ignored regions; dropping them silently prevents faithful evaluation masking later. Meanwhile, legacy `04_train.py` hardcoded `workers=0`, `plots=False`, and `optimizer="auto"`.
- **Decision:** Preserve pixel-space ignored boxes during conversion in `dataset/ignored_regions/{split}.json`, and validate training configs explicitly in `visdrone.training.trainer` (rejecting `optimizer="auto"` unless `allow_auto: true`; logging resolved config, git commit SHA, and split SHA-256 hashes per run).

## D-006 (2026-12): Governance Separation, CI & Solo Git Discipline

- **Context:** Mixing historical context into `AGENTS.md` bloats always-on agent rules, while local-only checks do not guard pushes.
- **Decision:** Separate operational rules (`AGENTS.md`) from project history/ADRs (`DECISIONS.md`); use atomic Conventional Commits on `main` gated on explicit human review; pin `ruff` rules in `pyproject.toml`; add `.editorconfig` and a CPU-only GitHub Actions workflow (`.github/workflows/ci.yml`) running `ruff check` and `pytest -m "not integration"`.

## D-007 (2026-12): Granular Detection Evaluator & Honest v1 Baseline on Official `val`

- **Context:** The v1 `yolov8s` baseline (`36.35%` mAP@0.5 / `21.21%` mAP@0.5:0.95) was measured on a leaked 322-image split of `DET-test-dev` without size-bucketed AP, ignored-region masking, confusion breakdowns, or GPU latency.
- **Decision:** Implemented a pure-NumPy COCO-style evaluator (`src/visdrone/evaluation/det_metrics.py`) supporting `AP_S`/`AP_M`/`AP_L`, VisDrone ignored-region FP masking (`IoA >= 0.5`), 11×11 confusion matrices, and synchronized single-image (`batch=1`) RTX 3060 timing in `evaluator.py`.
- **Recorded Honest v1 Baseline (official `DET-val`, `548` images, `38,759` GT boxes: `26,586` small / `11,105` medium / `1,068` large; `imgsz=640`, `conf=0.001`):**
  - **Ignored-masked COCO 101-pt:** `mAP@0.5 = 23.48%`, `mAP@0.5:0.95 = 13.09%`, `Recall@0.5 = 40.35%`, `AP_S = 6.76%`, `AP_M = 20.71%`, `AP_L = 30.69%` (`AP50_S = 15.38%`, `AP50_M = 35.92%`, `AP50_L = 40.73%`).
  - **Unmasked:** `mAP@0.5 = 23.02%`, `mAP@0.5:0.95 = 12.91%`, `AP_S = 6.58%`.
  - **Ultralytics `model.val()` (`rect=True`, continuous PR):** `mAP@0.5 = 26.17%`, `mAP@0.5:0.95 = 14.30%`, `P = 37.69%`, `R = 30.06%`.
  - **Latency (RTX 3060 Laptop GPU, `batch=1`, `imgsz=640`, `warmup=10`):** `mean = 28.45 ms`, `p50 = 26.40 ms`, `p95 = 39.00 ms` (`35.15 FPS`).
  - **Key Failure Modes:** Severe small-object bottleneck (`AP_S = 6.76%` across 68.6% of GT), rare/thin classes (`bicycle` 3.99%, `awning-tricycle` 9.13%, `tricycle` 10.79% AP@0.5), and fine-grained confusions at `conf=0.25` (`van -> car`: 809, `motor -> bicycle`: 248, `pedestrian -> people`: 239, `people -> pedestrian`: 216).

## D-008 (2026-12): Controlled Colab Pro Run Ladder (`R0/R1/R2`) & Traffic-Flow Evaluation Slices

- **Context:** The end goal of the pipeline is UAV traffic-flow analysis via multi-object tracking (`VisDrone2019-VID-val`), while `AP_S = 6.76%` at `640px` showed severe small-object degradation. Comparing `YOLO11s` (NMS-based) against `YOLO26s` (NMS-free `end2end: True`) at `1280px` requires identical hyperparameters so any accuracy or latency delta isolates architecture differences rather than augmentation or schedule drift.
- **Decision:**
  - Keep all 10 VisDrone classes during training so rare classes and benchmark comparability are preserved, while reporting `traffic_vehicles` (`car, van, truck, bus, motor`) and `mot_5` (`pedestrian, car, van, truck, bus`) slices plus operating-point Precision/Recall/F1 (`conf = 0.10, 0.25, 0.50`) and per-stage latency (`preprocess`, `inference`, `postprocess`) in `det_metrics.py` / `evaluator.py`.
  - Establish a 3-run controlled training ladder with `nbs=64`, `SGD` (`lr0=0.01`, `cos_lr=true`), `seed=42`, and `save_json=false`: `R0` (`configs/train/baseline_640.yaml`, `yolov8s @ 640`), `R1` (`configs/train/yolo11s_1280.yaml`, `yolo11s @ 1280`), and `R2` (`configs/train/yolo26s_1280.yaml`, `yolo26s @ 1280`), deferring `R3` (`yolo26s-p2`) until `R1` vs. `R2` results are compared.
  - Add Drive-persistent training/resumption CLI flags (`--project`, `--name`, `--save-period`, `--resume`) and `notebooks/colab_train.ipynb` (tracked via `!notebooks/*.ipynb` in `.gitignore`).

## D-009 (2026-12): Tiled SAHI Inference (`WBF` Cluster-Mean & Full-Frame Pass) and Run Comparison

- **Context:** Distant VisDrone objects (`<32² px`) lose spatial detail even at `imgsz=1280`, whereas naive sliding-window slicing cuts large vehicles (buses, trucks) across tile borders and standard multi-model WBF attenuates non-overlapping scores by dividing by total model/tile count.
- **Decision:**
  - Implement single-model overlapping tile slicing and pure-NumPy `wbf` / `nms` fusion (`src/visdrone/inference/tiling.py`) wired into `evaluate_detector` and `scripts/03_evaluate.py --tiled`.
  - Default `include_full_frame: true` alongside tile crops so large vehicles spanning tile seams keep whole-object context, and calibrate WBF cluster scores as `sum(w_i * s_i) / sum(w_i)` over contributing detections (plus optional `ios_thresh` containment filtering) so non-overlapping single-tile detections retain calibrated scores across `conf=0.10/0.25/0.50` operating points.
  - Add `src/visdrone/evaluation/compare.py` and `scripts/05_compare_runs.py` to tabulate saved `metrics.json` reports side by side across native and tiled modes.

## D-010 (2026-12): Sprint 2 Head-to-Head Results (`R1` vs. `R2` vs. Tiled) on Local RTX 3060

- **Context:** Trained controlled `1280px` runs on Colab Pro (`6,471` `DET-train` images, `seed=42`, `SGD`, `nbs=64`)—`R1` (`yolo11s`, early-stopped ep `82`, best ep `57`) and `R2` (`yolo26s`, early-stopped ep `79`, best ep `54`)—and evaluated all candidates uniformly (`batch=1`, `NVIDIA GeForce RTX 3060 Laptop GPU`, ignored-masked COCO 101-pt) on official `DET-val` (`548` images, `38,759` GT):
  - **`R2` (`yolo26s @ 1280`, native):** `mAP@0.5 = 53.67%`, `mAP@0.5:0.95 = 33.44%`, `AP_S = 24.58%`, `Traffic mAP@0.5 = 63.80%`, `MOT-5 mAP@0.5 = 64.27%`, `F1@0.25 = 70.97%` (`Traffic 78.13%`), `F1@0.10 = 65.44%`; `mean = 39.67 ms` (`p95 = 47.75 ms`, `25.2 FPS`; `pre 5.70 / infer 22.45 / post 2.47 ms`).
  - **`R1` (`yolo11s @ 1280`, native):** `mAP@0.5 = 53.17%`, `mAP@0.5:0.95 = 33.04%`, `AP_S = 24.53%`, `Traffic mAP@0.5 = 63.83%`, `MOT-5 mAP@0.5 = 64.04%`, `F1@0.25 = 70.49%` (`Traffic 77.95%`), `F1@0.10 = 63.98%`; `mean = 40.78 ms` (`p95 = 46.02 ms`, `24.5 FPS`; `pre 6.16 / infer 22.76 / post 2.43 ms`).
  - **`R2` (`yolo26s @ 1280`, `tiled-wbf@640`, `avg_tiles = 6.19`):** `mAP@0.5 = 52.38%`, `mAP@0.5:0.95 = 31.84%`, `AP_S = 23.78%`, `Traffic mAP@0.5 = 61.64%`, `MOT-5 mAP@0.5 = 62.35%`, `F1@0.25 = 66.50%`, `Recall@0.5 = 75.37%` (`Traffic 80.20%`); `mean = 256.85 ms` (`p95 = 446.38 ms`, `3.9 FPS`).
  - **`v1` baseline (`yolov8s @ 640`, native):** `mAP@0.5 = 23.48%`, `mAP@0.5:0.95 = 13.09%`, `AP_S = 6.76%`; `mean = 28.45 ms` (`p95 = 39.00 ms`, `35.15 FPS`).
- **Decision:**
  - Select **`R2` (`yolo26s @ 1280px`)** as the primary detector candidate (`+0.50 pts` mAP@0.5, `+0.40 pts` mAP@0.5:0.95, `+1.46 pts` F1@0.10 for dense crowds/ByteTrack low-score recovery, faster RTX 3060 mean latency, and NMS-free TensorRT graph), while retaining **`R1` (`yolo11s @ 1280px`)** as the NMS baseline for Sprint 3 TensorRT FP32/FP16/INT8 parity & latency comparison.
  - Use **native `1280px`** (not tiled WBF) for real-time UAV MOT (`25.2 FPS` PyTorch vs. `3.9 FPS` tiled); defer `R3` (`yolo26s-p2`) until Sprint 4 MOT error analysis shows whether tiny-object misses actually bottleneck track stability. Keep `DET-test-dev` strictly held out until final Sprint 3/4 evaluation.

## D-011 (2026-12): Deterministic ONNX Export Contracts (`YOLO26s` Dual Heads), Calibration Sampling, and ORT Parity

- **Context:** Preparing Sprint 3 C++17 TensorRT inference exposed an Ultralytics export subtlety (`ultralytics==8.4.230` `exporter.py:813`): `model.export(format="onnx")` with default `nms=None` disables `model.end2end` on `YOLO26s` and exports the `one2many` auxiliary head (`(1, 14, 33600)` requiring NMS), whereas passing explicit `nms=False` preserves the `one2one` NMS-free head (`(1, 1000, 6)`), matching Colab training validation (`56.12%` mAP@0.5).
- **Decision:**
  - Create `configs/trt_mot.yaml`, `src/visdrone/inference/export.py` (Ultralytics-parity `LetterBox(auto=False)` + dual `yolo_end2end` / `yolo_raw_nms` decoders), and `scripts/06_export_onnx.py` with explicit `--nms-free`.
  - Generate `splits/int8_calib_train.txt` (`300` frames stratified round-robin across all `208` `DET-train` sequences, `seed=42`, `0` overlap with `val`/`test_dev`, hashed in `splits/int8_calib_manifest.json`).
  - Export and verify all 3 static FP32 opset-17 `1×3×1280×1280` ONNX models on `DET-val` (`CUDAExecutionProvider`, RTX 3060 Laptop GPU):
    - `r2_yolo26s_e2e_1280.onnx` (`38.69 MB`, `yolo_end2end`, `[1, 1000, 6]`): **`mAP@0.5 = 56.14%`**, `mAP@0.5:0.95 = 34.84%`, `AP_S = 26.39%`, `Traffic mAP@0.5 = 66.94%`, `MOT-5 mAP@0.5 = 67.75%`, `F1@0.25 = 70.05%`, `mean = 66.09 ms` (`post = 0.24 ms`).
    - `r2_yolo26s_1280.onnx` (`38.67 MB`, `yolo_raw_nms` `one2many`, `[1, 14, 33600]`): **`mAP@0.5 = 54.02%`**, `mAP@0.5:0.95 = 33.74%`, `AP_S = 25.02%`, `Traffic = 64.23%`, `F1@0.25 = 71.32%` (`+0.35 pts` over PyTorch `one2many` `53.67%`).
    - `r1_yolo11s_1280.onnx` (`38.45 MB`, `yolo_raw_nms`, `[1, 14, 33600]`): **`mAP@0.5 = 52.94%`**, `mAP@0.5:0.95 = 32.90%`, `AP_S = 24.48%`, `Traffic = 63.49%`, `F1@0.25 = 70.54%` (`-0.23 pts` vs PyTorch `53.17%`).
  - Advance both `R2` (`one2one` e2e and `one2many` raw) and `R1` ONNX graphs into Step 3.2 C++17 TensorRT (`FP32`/`FP16`/`INT8`) because static INT8 calibration can degrade end-to-end TopK/class-index heads more than raw anchor grids.

## D-012: C++17 TensorRT 10.16 Engine Matrix & FP16 Selection for Sprint 4 MOT (Sprint 3, Steps 3.2–3.3)

- **Context:** Built the standalone C++17 inference library (`cpp/`, `visdrone_trt`) with MSVC `14.34`, CUDA `12.9`, TensorRT `10.16.1.11`, and OpenCV `5.1.0`, verified offline letterbox/NMS parity via `ctest`, and benchmarked 6 TensorRT engines (`FP32`, `FP16`, and 300-image `DET-train` `EntropyCalibrator2` `INT8`) across `R2` (`yolo26s` e2e & raw `one2many`) and `R1` (`yolo11s`) on full `DET-val` (`548` images, `38,759` GT boxes, `batch=1`, `imgsz=1280`, `conf=0.001`, `iou=0.7`, `max_det=500`, `warmup=10`) on the local RTX 3060 Laptop GPU.
- **Recorded `DET-val` Matrix (RTX 3060 Laptop GPU):**
  - `r2_yolo26s_e2e` **FP16** (`23.01 MB`): `mAP@0.5 = 56.09%` (`-0.05` vs ONNX), `mAP@0.5:0.95 = 34.83%` (`-0.01`), `AP_S = 26.37%` (`-0.02`), `Traffic = 66.88%`, `MOT-5 = 67.71%`, `F1@0.25 = 70.03%`, `mean = 19.42 ms` (`p50 = 19.37 ms`, `p95 = 20.00 ms`, **`51.49 FPS`**; `pre=5.79, infer=13.59, post=0.04 ms`).
  - `r2_yolo26s_e2e` **FP32** (`46.05 MB`): `mAP@0.5 = 56.12%` (`-0.02`), `mAP@0.5:0.95 = 34.84%` (`0.00`), `AP_S = 26.39%` (`0.00`), `Traffic = 66.90%`, `MOT-5 = 67.74%`, `F1@0.25 = 70.04%`, `mean = 36.13 ms` (`p50 = 35.56 ms`, `p95 = 39.96 ms`, `27.68 FPS`; `pre=6.83, infer=29.24, post=0.06 ms`).
  - `r2_yolo26s_e2e` **INT8** (`13.44 MB`): `mAP@0.5 = 40.45%` (`-15.69`), `mAP@0.5:0.95 = 23.94%` (`-10.90`), `AP_S = 16.47%`, `Traffic = 50.83%`, `MOT-5 = 51.78%`, `F1@0.25 = 57.43%`, `mean = 17.42 ms` (`p50 = 17.60 ms`, `p95 = 18.44 ms`, `57.39 FPS`; `pre=5.93, infer=11.42, post=0.07 ms`).
  - `r2_yolo26s_raw` **INT8** (`13.34 MB`): `mAP@0.5 = 40.43%` (`-13.59` vs raw ONNX), `mAP@0.5:0.95 = 23.78%` (`-9.96`), `AP_S = 16.13%`, `Traffic = 51.22%`, `MOT-5 = 51.76%`, `F1@0.25 = 61.76%`, `mean = 24.41 ms` (`p50 = 23.71 ms`, `p95 = 31.89 ms`, `40.96 FPS`; `pre=6.71, infer=13.10, post=4.61 ms`).
  - `r1_yolo11s` **FP16** (`22.35 MB`): `mAP@0.5 = 52.82%` (`-0.12` vs ONNX), `mAP@0.5:0.95 = 32.70%` (`-0.20`), `AP_S = 24.31%` (`-0.17`), `Traffic = 63.45%`, `MOT-5 = 63.62%`, `F1@0.25 = 70.34%`, `mean = 23.12 ms` (`p50 = 22.75 ms`, `p95 = 27.82 ms`, `43.26 FPS`; `pre=6.59, infer=13.62, post=2.92 ms`).
  - `r1_yolo11s` **INT8** (`12.96 MB`): `mAP@0.5 = 41.16%` (`-11.78` vs ONNX), `mAP@0.5:0.95 = 24.14%` (`-8.76`), `AP_S = 16.04%`, `Traffic = 51.58%`, `MOT-5 = 51.11%`, `F1@0.25 = 61.94%`, `mean = 21.61 ms` (`p50 = 21.59 ms`, `p95 = 26.31 ms`, `46.28 FPS`; `pre=5.95, infer=12.34, post=3.32 ms`).
- **Decision:** Select `r2_yolo26s_e2e_1280_fp16.engine` (`23.01 MB`) as the canonical Sprint 4 production detector. Do **not** deploy naive full-graph PTQ INT8 (`EntropyCalibrator2`).
- **Reason:**
  1. `r2_yolo26s_e2e` **FP16** delivers virtually lossless parity against TRT FP32 (`-0.03` mAP@0.5, `-0.01` mAP@0.5:0.95) and ONNX FP32 (`-0.05` mAP@0.5, `-0.01` mAP@0.5:0.95) at **`51.49 FPS` (`19.42 ms` mean, `0.04 ms` postprocess)** — `1.86×` faster than TRT FP32 (`27.68 FPS`), `2.04×` faster than PyTorch (`25.2 FPS`), and `3.41×` faster than ONNX Runtime (`15.1 FPS`), leaving ~`13.9 ms` headroom inside a `30 FPS` (`33.3 ms`) Sprint 4 MOT + CMC budget.
  2. Comparing `r2_yolo26s_e2e` (`40.45%`), `r2_yolo26s_raw` (`40.43%`), and `r1_yolo11s` (`41.16%`) proves that naive full-graph `EntropyCalibrator2` PTQ degrades **all three** `1280px` graphs similarly (`-11.8` to `-15.7 pts` mAP@0.5, `-8.8` to `-10.9 pts` mAP@0.5:0.95) for only `+3–6 FPS` over FP16; recovering INT8 accuracy on dense tiny-object VisDrone features would require Quantization-Aware Training (QAT) or ModelOpt sensitivity-based Q/DQ layer exclusion.
  3. Held-out `DET-test-dev` (`splits/det_test_dev.txt`) remains untouched until final locked evaluation is explicitly approved.

## D-013: Locked Held-Out `DET-test-dev` Final Evaluation (`r2_yolo26s_e2e_1280_fp16.engine`)

- **Context:** After freezing the detector at `r2_yolo26s_e2e_1280_fp16.engine` (`D-012`), ran the single locked post-freeze evaluation across all `1,610` images (`75,101` GT boxes: `50,836` small, `21,856` medium, `2,409` large) of `VisDrone2019-DET-test-dev` (`test_dev_sequence_overlaps = 0` against `DET-train`), with official VisDrone ignored-region FP masking, `imgsz=1280`, `conf=0.001`, `iou=0.7`, `max_det=500`, `warmup=10`, `batch=1` on `NVIDIA GeForce RTX 3060 Laptop GPU`.
- **Recorded `DET-test-dev` Metrics (`metrics.json`):**
  - **Overall:** `mAP@0.5 = 45.70%`, `mAP@0.5:0.95 = 26.97%`, `AP_S = 16.90%`, `AP_M = 37.75%`, `AP_L = 49.62%`, `recall@0.5 = 75.67%`, `F1@0.25 = 62.77%` (`P=72.34%`, `R=55.44%`).
  - **Tracking / Traffic Slices:** `Traffic` (`5` vehicle classes, `45,288` GT): `mAP@0.5 = 59.18%`, `mAP@0.5:0.95 = 38.13%`, `F1@0.25 = 71.07%`; `MOT-5` (`60,449` GT): `mAP@0.5 = 59.10%`, `mAP@0.5:0.95 = 37.99%`.
  - **Per-Class `AP@0.5` (`AP@0.5:0.95`):** `car` `82.81%` (`53.60%`), `bus` `64.43%` (`46.86%`), `truck` `52.44%` (`35.40%`), `motor` `48.17%` (`21.33%`), `van` `48.06%` (`33.45%`), `pedestrian` `47.78%` (`20.64%`), `people` `30.62%` (`11.89%`), `tricycle` `29.36%` (`16.96%`), `awning-tricycle` `29.22%` (`18.22%`), `bicycle` `24.11%` (`11.38%`).
  - **Latency (RTX 3060, `1,610` frames):** `mean = 20.26 ms` (`p50 = 19.65 ms`, `p95 = 24.33 ms`, **`49.35 FPS`**; `pre=5.86, infer=14.37, post=0.03 ms`).
- **Generalization Assessment:** Relative to `DET-val` (`56.09%` / `34.83%` / `26.37%` `AP_S`), `DET-test-dev` drops `-10.39` pts `mAP@0.5`, `-7.86` pts `mAP@0.5:0.95`, and `-9.47` pts `AP_S` (`Traffic -7.70` pts, `MOT-5 -8.61` pts), consistent with published VisDrone `val` → `test-dev` hardness gaps and removing the upstream `5.1%` `DET-val` sequence overlap. Dominant `conf=0.25` confusions remain `van -> car` (`2,068`), `car -> van` (`1,005`), `people -> pedestrian` (`350`), `bicycle -> motor` (`306`), and `bus -> truck` (`267`).
- **Decision:** Keep `r2_yolo26s_e2e_1280_fp16.engine` locked with zero tuning on `DET-test-dev` and proceed to Sprint 4 C++17 MOT + Optical-Flow CMC on `VisDrone2019-VID-val`.

## D-014: C++17 ByteTrack MOT + Sparse Optical-Flow CMC & `VID-val` Ablation (Sprint 4)

- **Context:** Implemented the C++17 8-state Kalman + two-stage ByteTrack tracker (`kalman_tracker.hpp`/`.cpp`), Sparse Optical-Flow + RANSAC partial-affine CMC (`cmc.hpp`/`.cpp`), `visdrone_track_cli.cpp`, offline `ctest` suite (`test_mot_cmc.cpp`), and pure-NumPy Python MOT evaluator (`mot_metrics.py`, `scripts/08_eval_mot.py`, `tests/test_mot_metrics.py`) with zero-tuning defaults from `configs/trt_mot.yaml` (`high_conf=0.50`, `low_conf=0.10`, `match_iou=0.30`, `second_match_iou=0.50`, `max_age=30`, `min_hits=3`). Initial profiling with unconstrained `0.5×` downscale (`max_corners=400`) + concurrent `--save-video` MP4 encoding ran at `90.71 ms` (`11.02 FPS`, `cmc=35.14 ms` peaking at `66.18 ms` on 4K `uav0000268`). Clamping CMC working width (`cmc_max_width=640`, `max_corners=200`, resizing before grayscale conversion) dropped CMC overhead **4.2×** (`8.36 ms` sequential), and adding `std::async` CPU/GPU pipelining (`estimate_using_prev_mask` + `set_last_detections`) overlapped CMC with TensorRT inference to cut mean wall-clock frame time by a further `7.61 ms` (`21.48 FPS -> 25.68 FPS`, `p50=32.75 ms`).
- **Recorded `VisDrone2019-VID-val` CMC Ablation (`2,846` frames, non-video benchmark):**
  - **`mot_5` (official VisDrone-MOT 5-class, `72,690` GT, `473` GT tracks):**
    - Without CMC: `HOTA=47.40%` (`DetA=43.18%`, `AssA=53.86%`), `MOTA=42.19%`, `IDF1=57.29%`, `P=74.95%`, `R=65.06%`, `IDSW=820`, `Frag=1276`, `mean=31.97 ms` (`31.28 FPS`)
    - Sequential CMC (`640px`): `HOTA=52.02%` (`DetA=44.30%`, `AssA=62.91%`), `MOTA=42.79%`, `IDF1=64.98%`, `P=73.01%`, `R=68.53%`, `IDSW=300` (`-63.4%`), `Frag=1165`, `mean=46.56 ms` (`21.48 FPS`)
    - Async CMC (`640px`, default): **`HOTA=51.95%`** (`DetA=44.29%`, `AssA=62.75%`), **`MOTA=42.76%`**, **`IDF1=64.85%`**, `P=72.99%`, **`R=68.53%`**, **`IDSW=303`** (`-517` / `-63.0%`), **`Frag=1167`**, **`mean=38.95 ms`** (`p50=32.75 ms`, **`25.68 FPS`**)
  - **`traffic_vehicles` (`car, van, truck, bus, motor`, `52,311` GT, `346` GT tracks):**
    - Without CMC: `HOTA=46.29%`, `MOTA=32.52%`, `IDF1=55.51%`, `IDSW=391`, `Frag=659`
    - Async CMC (`640px`): **`HOTA=50.46%`** (`+4.17 pts`), `MOTA=32.20%` (`-0.32 pts`), **`IDF1=61.34%`** (`+5.83 pts`), **`IDSW=173`** (`-218`), `Frag=660` (`+1`)
  - **`all_10` (`114,132` GT, `758` GT tracks):**
    - Without CMC: `HOTA=43.21%`, `MOTA=35.56%`, `IDF1=52.45%`, `IDSW=1548`, `Frag=2253`
    - Async CMC (`640px`): **`HOTA=47.74%`** (`+4.53 pts`), `MOTA=36.04%` (`+0.48 pts`), **`IDF1=59.60%`** (`+7.15 pts`), **`IDSW=984`** (`-564`), **`Frag=2221`** (`-32`)
- **Sequence & Runtime Notes (`2,846` frames, RTX 3060 Laptop GPU):**
  - `--cmc off`: `mean=31.97 ms` (`31.28 FPS`; `pre=6.49, infer=25.22, post=0.02, track=0.25 ms`).
  - `--cmc on --cmc-max-width 640 --async-cmc off`: `mean=46.56 ms` (`21.48 FPS`; `pre=6.81, infer=31.11, post=0.02, cmc=8.36, track=0.26 ms`).
  - `--cmc on --cmc-max-width 640 --async-cmc on`: `mean=38.95 ms` (`25.68 FPS`, **`p50=32.75 ms`**, `p95=79.14 ms`; overlapped timers `pre=12.11, infer=26.47, post=0.02, cmc=11.08, track=0.30 ms`), clearing `30 FPS` on `uav0000086` (`26.49 ms` / `37.7 FPS`), `uav0000182` (`28.52 ms` / `35.1 FPS`), and `uav0000339` (`31.61 ms` / `31.6 FPS`), while high-res `uav0000268_05773_v` ran `51.91 ms` (and remained detector-recall limited at `Recall=22.76%`).
- **Decision:** Adopt `cmc_max_width: 640` (`max_corners: 200`) + `std::async` CPU/GPU CMC overlap as the default Sprint 4 pipeline (`-517` IDSW / `+4.55 pts` HOTA at `-0.07 pts` vs. sequential CMC and `+4.20 FPS` wall-clock gain). Removing the remaining CPU OpenCV resize contention (`pre=12.11 ms`) via CUDA letterbox preprocessing would push aggregate `mean_ms` below `33 ms` across 4K streams too.

