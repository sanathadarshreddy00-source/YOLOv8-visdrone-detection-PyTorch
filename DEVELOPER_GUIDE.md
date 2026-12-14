# Developer Guide

Quick reference for working in this repository locally (Windows + RTX 3060) and on Google Colab Pro.

## Environment Setup

This repo uses a local Python 3.10 virtual environment managed with `uv`:

```powershell
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[dev,export]"
```

Because `pyproject.toml` installs `visdrone` in editable `src`-layout mode, scripts, tests, and tools work from **any** working directory without setting `PYTHONPATH`.

## Path Resolution & Colab Portability

- `configs/paths.yaml` defines raw dataset folders under `raw.data_root` (default `data/raw/VisDrone2019`) and processed/output folders relative to `PROJECT_ROOT`.
- To override the raw dataset root (e.g., on Google Colab Pro), set `VISDRONE_DATA_ROOT`:
  ```bash
  export VISDRONE_DATA_ROOT=/content/drive/MyDrive/datasets/VisDrone2019
  ```
- Never put machine-specific absolute paths in `configs/visdrone.yaml`; `visdrone.utils.paths.write_ultralytics_data_yaml()` generates `configs/visdrone_runtime.yaml` (gitignored) automatically during training and evaluation.

## C++17 & TensorRT 10.16 Build (`cpp/`)

Requires VS 2022 MSVC (`x64`), CUDA Toolkit (`12.9`), TensorRT (`10.16.1.11` under `C:\TensorRT`), and OpenCV (`5.1.0` under `C:\opencv`):

```powershell
$env:PATH = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;" + $env:PATH
cd cpp
cmake --preset win-release
cmake --build --preset win-release
ctest --preset win-release --output-on-failure
cd ..
```

## Export, TensorRT & MOT CLI Reference

```powershell
# Static opset-17 ONNX export + ONNX CUDA parity eval
.venv\Scripts\python.exe scripts\06_export_onnx.py --weights <best.pt> --tag r2_yolo26s_e2e --nms-free --generate-calib --eval-val

# Build TensorRT FP16 engine and evaluate on DET-val or held-out DET-test-dev
$env:PATH = "C:\TensorRT\TensorRT-10.16.1.11\lib;C:\TensorRT\TensorRT-10.16.1.11\bin;C:\opencv\opencv\build\x64\vc16\bin;" + $env:PATH
.\cpp\build\Release\visdrone_infer_cli.exe --onnx runs\detect\exports\r2_yolo26s_e2e_1280.onnx --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --precision fp16 --images-dir dataset\images\val --output-json runs\detect\exports\r2_e2e_fp16_val_preds.json
.venv\Scripts\python.exe scripts\07_eval_trt_predictions.py --predictions runs\detect\exports\r2_e2e_fp16_val_preds.json --split val

# Run C++17 ByteTrack + std::async Optical-Flow CMC ablation and score MOT metrics
.\cpp\build\Release\visdrone_track_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --input data\raw\VisDrone2019\VisDrone2019-VID-val\sequences --batch-sequences --output-dir runs\mot\vid_val_no_cmc --cmc off
.\cpp\build\Release\visdrone_track_cli.exe --engine runs\detect\exports\r2_yolo26s_e2e_1280_fp16.engine --input data\raw\VisDrone2019\VisDrone2019-VID-val\sequences --batch-sequences --output-dir runs\mot\vid_val_with_cmc_async --cmc on --cmc-max-width 640 --async-cmc on
.venv\Scripts\python.exe scripts\08_eval_mot.py --pred-dir runs\mot\vid_val_with_cmc_async --compare-dir runs\mot\vid_val_no_cmc --output-json runs\mot\vid_val_ablation_async.json
```

## Testing & Linting

```powershell
# Fast unit + materialized dataset integrity tests
.venv\Scripts\pytest.exe -v -m "not integration"

# Ultralytics dataloader + GPU inference smoke tests
.venv\Scripts\pytest.exe -v -m integration

# Lint check
.venv\Scripts\ruff.exe check src scripts tests tools
```

## Working Rules

- Never train or tune on `test_dev` (`VisDrone2019-DET-test-dev`); keep `splits/det_test_dev.txt` strictly held out.
- Always use `visdrone.utils.paths` helpers rather than CWD-relative or hardcoded paths.
- Keep `runs/detect/yolov8s_20260224_1745502/` untouched as the v1 historical artifact.
