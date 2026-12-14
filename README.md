# VisDrone2019 Aerial Perception — Real-Time TensorRT Detection & Multi-Object Tracking

End-to-end UAV perception system for **real-time aerial object detection and multi-object tracking (MOT)** on an edge laptop GPU (NVIDIA RTX 3060 6 GB), built as a perception front-end for downstream applications such as traffic flow monitoring. Python (`src/visdrone/`) handles dataset curation, Colab Pro training, ONNX export, and COCO/MOT evaluation; C++17 (`cpp/`) owns TensorRT 10.16 FP16 inference, two-stage ByteTrack association, and asynchronous optical-flow Camera Motion Compensation (CMC).

![Drone Camera Motion Compensation Comparison](docs/assets/stage3_cmc_ablation.gif)

*Live comparison on panning sequence `uav0000339_00001_v`: without compensation (left), rapid UAV camera rotation breaks track continuity and churns new IDs (`106` cumulative IDs); adding background optical-flow CMC (right) keeps vehicle and pedestrian IDs locked (`66` cumulative IDs).*

### Highlights at a Glance

| Pillar | Selected Design | Key Verified Outcome |
| --- | --- | --- |
| **Aerial Detector** | NMS-free `YOLO26s` @ `1280px` | `56.09%` mAP@0.5 (`DET-val`), `45.70%` locked `DET-test-dev` (`59.18%` Traffic) |
| **Edge Runtime** | C++17 + TensorRT 10.16 `FP16` | **51.5 FPS** (`19.42 ms`) on RTX 3060 (`-0.05` pts parity vs. ONNX FP32) |
| **UAV Tracking** | ByteTrack + `std::async` `640px` CMC | **-63.0% ID switches** (`820 -> 303`), `+4.55 pts` HOTA, `30.5 FPS` median (`p50`) |
| **Engineering** | `src`-layout + CMake `ctest` + CI | `56` Python unit tests + `2` integration + `2` C++ suites + 14 ADRs in [DECISIONS.md](DECISIONS.md) |

---

## System Architecture

```mermaid
flowchart LR
    A["UAV Frames (RGB)"] --> B["Letterbox Preprocess + HWC->NCHW (C++)"]
    A -->|"std::async CPU Thread"| E["Sparse Optical-Flow CMC (640px PyrLK + RANSAC)"]
    B --> C["TensorRT 10.16 FP16 Engine (YOLO26s 1280px, 13.6 ms)"]
    C --> D["End-to-End Decode (0.04 ms)"]
    D --> F["8-State Kalman Predict + CMC State/Cov Warp"]
    E --> F
    F --> G["Two-Stage ByteTrack (Hungarian High/Low Conf)"]
    G --> H["VisDrone-MOT Tracks + Trajectories"]
```

Training runs in Python on Colab Pro so heavy `1280px` batches are never bottlenecked by 6 GB local VRAM, while deployment runs natively in C++17 (`visdrone_trt`) on the local RTX 3060. Overlapping background optical-flow CMC with GPU inference via `std::async` keeps tracking quality virtually lossless while hiding CMC latency behind TensorRT execution.

---

## Stage 1 — High-Resolution Aerial Detection

Standard `640px` detectors erase distant vehicles and pedestrians (`68.6%` of VisDrone ground truth is smaller than `32x32` pixels). Comparing `YOLO11s` (NMS) against NMS-free `YOLO26s` (`R2`) under identical `1280px` hyperparameters isolated architecture effects and showed that native `1280px` inference outperforms SAHI `640px` tiled slicing (`avg_tiles = 6.19`), which clipped boxes along tile seams and dropped throughput to `3.9 FPS`.

![Stage 1 Aerial Detection Proof](docs/assets/stage1_detection_proof.png)

| Model / Variant | Split | imgsz | mAP@0.5 | mAP@0.5:0.95 | AP_S | MOT-5 mAP@0.5 | FPS (PyTorch / TRT) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v1 baseline` (`yolov8s`) | `DET-val` | 640 | 23.48% | 13.09% | 6.76% | n/a | 35.1 (PyTorch) |
| `R1` (`yolo11s`, NMS) | `DET-val` | 1280 | 53.17% | 33.04% | 24.53% | 64.04% | 24.5 (PyTorch) |
| `R2` (`yolo26s`, tiled SAHI@640) | `DET-val` | 1280 | 52.38% | 31.84% | 23.78% | 62.35% | 3.9 (PyTorch) |
| `R2` (`yolo26s`, native) | `DET-val` | 1280 | **53.67%** | **33.44%** | **24.58%** | **64.27%** | 25.2 (PyTorch) |
| **`R2` (`yolo26s` e2e FP16)** | **`DET-test-dev` (Locked)** | 1280 | **45.70%** | **26.97%** | **16.90%** | **59.10%** | **49.4 (TRT FP16)** |

*Evaluated with official VisDrone ignored-region FP masking (`category == 0`). `DET-test-dev` (`1,610` images, `75,101` GT boxes, `0` sequence overlap with `DET-train`) was kept strictly untouched until post-freeze evaluation (`59.18%` `Traffic` mAP@0.5, `62.77%` F1@0.25).*

---

## Stage 2 — C++17 + TensorRT 10.16 Edge Runtime

Exporting `YOLO26s` end-to-end (`one2one` TopK graph) to static opset-17 ONNX and compiling to TensorRT 10.16 `FP16` in C++17 cuts frame latency from `39.67 ms` (`PyTorch`) to **`19.42 ms` (`51.5 FPS`)** with virtually zero accuracy drop (`-0.05` pts mAP@0.5 vs. ONNX FP32), leaving ~`13.9 ms` inside a 30 FPS budget for tracking and camera motion compensation. We also tested naive full-graph `EntropyCalibrator2` INT8 PTQ across both `YOLO26s` and `YOLO11s`, and rejected it after all three models collapsed by `11.8–15.7` mAP@0.5 points for minimal FPS gain.

![Stage 2 TensorRT Accuracy vs FPS Pareto](docs/assets/stage2_tensorrt_pareto.png)

| Precision / Runtime (`R2` `yolo26s` e2e, `DET-val`) | Engine MB | mAP@0.5 | mAP@0.5:0.95 | AP_S | Mean ms | p95 ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch (native) | — | 53.67% | 33.44% | 24.58% | 39.67 | 47.75 | 25.2 |
| ONNX Runtime CUDA (FP32) | — | **56.14%** | **34.84%** | **26.39%** | 66.09 | 70.02 | 15.1 |
| C++17 TensorRT `FP32` | 46.05 | 56.12% | **34.84%** | **26.39%** | 36.13 | 39.96 | 27.7 |
| **C++17 TensorRT `FP16` (Selected)** | **23.01** | **56.09%** | **34.83%** | **26.37%** | **19.42** | **20.00** | **51.5** |
| C++17 TensorRT `INT8` (300-img PTQ) | 13.44 | 40.45% | 23.94% | 16.47% | 17.42 | 18.44 | 57.4 |

---

## Stage 3 — Aerial MOT + Async Optical-Flow CMC

A constant-velocity 8-state Kalman filter + two-stage ByteTrack tracker alone (`0.26 ms/frame`) breaks track IDs whenever the UAV pans or rotates aggressively. To solve this without sacrificing real-time speed, `SparseOptFlowCMC` masks out foreground detection boxes, tracks background Shi-Tomasi corners via pyramidal Lucas-Kanade (`cv::calcOpticalFlowPyrLK`) capped at `640px` width, fits a 4-DOF RANSAC partial-affine warp (`cv::estimateAffinePartial2D`), and transforms predicted Kalman states and covariances—running concurrently with GPU TensorRT inference on a `std::async` CPU thread.

![Stage 3 MOT and CMC Ablation](docs/assets/stage3_cmc_metrics.png)

| Variant (`VisDrone2019-VID-val`, `mot_5`: `72,690` GT) | HOTA | MOTA | IDF1 | Precision | Recall | IDSW | Frag | AssA | Mean ms | p50 ms | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Without CMC | 47.40% | 42.19% | 57.29% | **74.95%** | 65.06% | 820 | 1276 | 53.86% | **31.97** | **24.35** | **31.3** |
| With CMC (`640px`, sequential) | **52.02%** | **42.79%** | **64.98%** | 73.01% | **68.53%** | **300** | **1165** | **62.91%** | 46.56 | 37.37 | 21.5 |
| **With CMC (`640px`, `std::async` Default)** | 51.95% | 42.76% | 64.85% | 72.99% | **68.53%** | 303 | 1167 | 62.75% | **38.95** | **32.75** | **25.7** |

- **Additional slices (`Async CMC` vs. `Without CMC`):** `traffic_vehicles` (`52,311` GT) reached **`50.46%` HOTA** (`+4.17 pts`), **`61.34%` IDF1** (`+5.83 pts`), and cut IDSW **`391 -> 173` (`-55.8%`)**; `all_10` (`114,132` GT) reached **`47.74%` HOTA** (`+4.53 pts`) and cut IDSW **`1548 -> 984`**.
- **Per-sequence throughput:** Standard-resolution streams clear `30 FPS` end-to-end with async CMC (`uav0000086`: **`37.7 FPS`**, `uav0000182`: **`35.1 FPS`**, `uav0000339`: **`31.6 FPS`**), and the median across all `2,846` frames is **`32.75 ms` (`30.5 FPS`)**.

---

## Engineering Trade-Offs & Limitations

- **High-altitude 4K recall & laptop GPU headroom:** On `978`-frame 4K `uav0000268_05773_v`, tiny-object recall drops (`22.76%`) and sustained laptop GPU load + OpenCV CPU resize contention (`pre = 12.11 ms`) lift frame time to `51.91 ms`; moving letterbox preprocessing onto CUDA would eliminate CPU resize contention and lift aggregate `--cmc on` above `30 FPS`.
- **Naive PTQ INT8 collapse:** Both `YOLO26s` and `YOLO11s` lost `~12–16` mAP@0.5 points under post-training entropy calibration; recovering INT8 accuracy on dense tiny aerial objects requires QAT or ModelOpt selective layer exclusion.
- **Precision vs. recall trade-off under CMC:** Keeping low-confidence (`0.10`) ByteTrack Stage 2 tracks active during motion blur lifted `mot_5` recall by `+3.46 pts` while trading `-1.96 pts` precision.
- **v1 prototype audit lesson:** An earlier `640px` `yolov8s` baseline (`36.35%` reported val mAP@0.5) was found to have trained on a random frame split with `99.1%` sequence overlap (`23.48%` on unseen `DET-val`). Full split manifests with SHA-256 verification now enforce zero overlap against `DET-test-dev` and log the upstream `5.1%` `DET-train`/`DET-val` sequence overlap (full decision trail in [DECISIONS.md](DECISIONS.md)).

---

## Quickstart & Repository Map

Full setup, Colab Pro portability, and CLI flags live in [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) and [DATA_LOCATION.md](DATA_LOCATION.md).

```powershell
# 1. Python environment & verification (56 unit tests + lint)
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[dev,export]"
.venv\Scripts\pytest.exe -v -m "not integration"

# 2. Build C++17 + TensorRT 10.16 library & run ctest (2/2 suites)
cd cpp && cmake --preset win-release && cmake --build --preset win-release && ctest --preset win-release && cd ..

# 3. Run C++17 ByteTrack + async CMC & evaluate HOTA / MOTA / IDF1 ablation
cpp\build\Release\visdrone_track_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --input data\raw\VisDrone2019\VisDrone2019-VID-val\sequences --batch-sequences --output-dir runs\mot\vid_val_with_cmc_async --cmc on --cmc-max-width 640 --async-cmc on
.venv\Scripts\python.exe scripts\08_eval_mot.py --pred-dir runs\mot\vid_val_with_cmc_async --compare-dir runs\mot\vid_val_no_cmc
```

- [cpp/](cpp/) — C++17 TensorRT inference, `SparseOptFlowCMC`, `ByteTracker`, CLI runners, and `ctest` unit suites.
- [src/visdrone/](src/visdrone/) — Dataset curation, sequence-grouped splitting, Colab/local trainer, SAHI & ONNX utilities, COCO/MOT evaluators.
- [configs/](configs/) — Canonical dataset paths, training hyperparams (`yolo26s_1280.yaml`, `yolo11s_1280.yaml`), and `trt_mot.yaml`.
- [scripts/](scripts/) & [tools/](tools/) — Thin CLI entry points (`01`–`08`) and README asset generator.
- [tests/](tests/) & [splits/](splits/) — Deterministic CPU/integration `pytest` suite and SHA-256 tracked split manifests.
- [DECISIONS.md](DECISIONS.md) & [legacy/](legacy/) — Architecture Decision Records (`D-001`–`D-014`) and archived v1 baseline artifacts.

---

## References

- VisDrone2019 Benchmark: http://aiskyeye.com/
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics
- NVIDIA TensorRT: https://developer.nvidia.com/tensorrt
