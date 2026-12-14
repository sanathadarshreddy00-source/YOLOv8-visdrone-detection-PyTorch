"""ONNX export, DET-train INT8 calibration sampling, and ONNX Runtime parity evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from visdrone.data.convert import VisDroneConverter
from visdrone.evaluation.det_metrics import (
    ImageDetections,
    evaluate_detections,
    load_yolo_ground_truth,
)
from visdrone.inference.tiling import fuse_detections_nms
from visdrone.utils import paths
from visdrone.utils.logging import get_git_commit_hash

_DLL_HANDLES: list[Any] = []


def load_trt_mot_config(config_path: Path | str = "configs/trt_mot.yaml") -> dict[str, Any]:
    """Load ``configs/trt_mot.yaml`` relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"TRT/MOT config not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_split_stems(split_file: Path) -> set[str]:
    if not split_file.is_file():
        return set()
    stems: set[str] = set()
    for line in split_file.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if item:
            stems.add(Path(item).stem)
    return stems


def generate_calibration_list(
    *,
    num_images: int = 300,
    seed: int = 42,
    train_images_dir: Path | str | None = None,
    list_path: Path | str | None = None,
    manifest_path: Path | str | None = None,
    forbidden_stems: set[str] | None = None,
) -> dict[str, Any]:
    """Sample a stratified, leak-free INT8 calibration list strictly from ``DET-train``."""
    if num_images <= 0:
        raise ValueError(f"num_images must be positive, got {num_images}.")

    img_dir = (
        paths.resolve_config_path(train_images_dir)
        if train_images_dir is not None
        else paths.DATASET / "images" / "train"
    )
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Training images directory not found: {img_dir}")

    all_images = sorted(
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not all_images:
        raise FileNotFoundError(f"No training images found under {img_dir}")

    if forbidden_stems is None:
        forbidden = _load_split_stems(paths.SPLITS / "det_val.txt") | _load_split_stems(
            paths.SPLITS / "det_test_dev.txt"
        )
    else:
        forbidden = set(forbidden_stems)

    seq_buckets: dict[str, list[Path]] = {}
    for p in all_images:
        seq_id = p.stem.split("_")[0]
        seq_buckets.setdefault(seq_id, []).append(p)

    rng = random.Random(int(seed))
    seq_keys = sorted(seq_buckets.keys())
    rng.shuffle(seq_keys)
    for key in seq_keys:
        rng.shuffle(seq_buckets[key])

    target = min(int(num_images), len(all_images))
    selected: list[Path] = []
    cursors = {key: 0 for key in seq_keys}
    while len(selected) < target:
        progressed = False
        for key in seq_keys:
            idx = cursors[key]
            bucket = seq_buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                cursors[key] = idx + 1
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break

    overlap = sorted({p.stem for p in selected} & forbidden)
    if overlap:
        raise ValueError(
            f"Leakage detected: {len(overlap)} calibration images appear in val/test_dev "
            f"(first 5: {overlap[:5]})."
        )

    out_list = (
        paths.resolve_config_path(list_path)
        if list_path is not None
        else paths.SPLITS / "int8_calib_train.txt"
    )
    out_manifest = (
        paths.resolve_config_path(manifest_path)
        if manifest_path is not None
        else paths.SPLITS / "int8_calib_manifest.json"
    )
    out_list.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    rel_lines: list[str] = []
    for p in sorted(selected):
        try:
            rel_lines.append(p.resolve().relative_to(paths.PROJECT_ROOT.resolve()).as_posix())
        except ValueError:
            rel_lines.append(p.resolve().as_posix())

    out_list.write_text("\n".join(rel_lines) + "\n", encoding="utf-8")
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "split": "train",
        "num_images": len(rel_lines),
        "unique_sequences": len({Path(line).stem.split("_")[0] for line in rel_lines}),
        "seed": int(seed),
        "list_path": str(out_list),
        "sha256": _sha256_file(out_list),
        "forbidden_overlap": 0,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _extract_tensor_dims(tensor_info: Any) -> list[int | str]:
    dims: list[int | str] = []
    for dim in tensor_info.type.tensor_type.shape.dim:
        if dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        elif dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append(-1)
    return dims


def infer_decoder_type(output_shape: list[int | str]) -> str:
    """Infer YOLO decoder layout from ONNX primary output shape."""
    if len(output_shape) == 3 and output_shape[2] == 6:
        return "yolo_end2end"
    if (
        len(output_shape) == 3
        and isinstance(output_shape[1], int)
        and isinstance(output_shape[2], int)
        and 5 <= output_shape[1] <= 100
        and output_shape[2] > output_shape[1]
    ):
        return "yolo_raw_nms"
    return "unknown"


def inspect_onnx_model(onnx_path: Path | str) -> dict[str, Any]:
    """Inspect ONNX I/O tensor names, shapes, opset, size, and inferred decoder layout."""
    import onnx

    resolved = paths.resolve_config_path(onnx_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX model not found: {resolved}")

    model = onnx.load(str(resolved), load_external_data=False)
    inputs = [{"name": inp.name, "shape": _extract_tensor_dims(inp)} for inp in model.graph.input]
    outputs = [{"name": out.name, "shape": _extract_tensor_dims(out)} for out in model.graph.output]
    opset = int(model.opset_import[0].version) if model.opset_import else None
    decoder_type = infer_decoder_type(outputs[0]["shape"]) if outputs else "unknown"

    return {
        "onnx_path": str(resolved),
        "size_mb": round(resolved.stat().st_size / 1e6, 3),
        "sha256": _sha256_file(resolved),
        "opset": opset,
        "inputs": inputs,
        "outputs": outputs,
        "decoder_type": decoder_type,
    }


def _read_split_manifest_meta() -> dict[str, Any] | None:
    manifest_path = paths.SPLITS / "split_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "counts": manifest.get("counts"),
        "sha256": manifest.get("sha256"),
        "sequence_overlaps": manifest.get("sequence_overlaps"),
        "test_dev_sequence_overlaps": manifest.get("test_dev_sequence_overlaps"),
    }


def export_to_onnx(
    weights_path: Path | str,
    output_dir: Path | str | None = None,
    *,
    imgsz: int = 1280,
    opset: int = 17,
    simplify: bool = True,
    dynamic: bool = False,
    nms: bool | None = None,
    tag: str | None = None,
    yolo_cls: type[Any] | None = None,
) -> dict[str, Any]:
    """Export a PyTorch YOLO checkpoint to deterministic static FP32 ONNX + metadata sidecar."""
    resolved_weights = paths.resolve_config_path(weights_path)
    if not resolved_weights.is_file():
        raise FileNotFoundError(f"Weights checkpoint not found: {resolved_weights}")

    out_dir = (
        paths.resolve_config_path(output_dir)
        if output_dir is not None
        else paths.RUNS_PROJECT / "exports"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    run_tag = tag or resolved_weights.parent.parent.name or resolved_weights.stem
    target_onnx = out_dir / f"{run_tag}_{int(imgsz)}.onnx"

    if yolo_cls is None:
        from ultralytics import YOLO

        yolo_cls = YOLO

    model = yolo_cls(str(resolved_weights))
    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "imgsz": int(imgsz),
        "opset": int(opset),
        "simplify": bool(simplify),
        "dynamic": bool(dynamic),
        "batch": 1,
        "half": False,
    }
    if nms is not None:
        export_kwargs["nms"] = bool(nms)
    exported_ref = model.export(**export_kwargs)
    exported_path = Path(str(exported_ref))
    if not exported_path.is_file():
        raise FileNotFoundError(f"Ultralytics ONNX export missing at {exported_path}")

    if exported_path.resolve() != target_onnx.resolve():
        shutil.copy2(exported_path, target_onnx)

    onnx_meta = inspect_onnx_model(target_onnx)
    sidecar = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit_hash(),
        "weights": str(resolved_weights),
        "onnx_path": str(target_onnx),
        "export_args": {
            "imgsz": int(imgsz),
            "opset": int(opset),
            "simplify": bool(simplify),
            "dynamic": bool(dynamic),
            "nms": nms,
            "batch": 1,
            "half": False,
        },
        "split_manifest": _read_split_manifest_meta(),
        "onnx": onnx_meta,
    }
    sidecar_path = target_onnx.with_suffix(".export.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    sidecar["sidecar_path"] = str(sidecar_path)
    return sidecar


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: int = 1280,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize and pad a BGR image identically to Ultralytics ``LetterBox(auto=False)``."""
    import cv2

    orig_h, orig_w = image_bgr.shape[:2]
    ratio = min(float(target_size) / orig_h, float(target_size) / orig_w)
    new_unpad = (round(orig_w * ratio), round(orig_h * ratio))
    dw = (target_size - new_unpad[0]) / 2.0
    dh = (target_size - new_unpad[1]) / 2.0

    if (orig_w, orig_h) != new_unpad:
        resized = cv2.resize(image_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top = round(dh - 0.1)
    bottom = round(dh + 0.1)
    left = round(dw - 0.1)
    right = round(dw + 0.1)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return padded, ratio, (left, top)


def preprocess_bgr_to_nchw(
    image_bgr: np.ndarray,
    target_size: int = 1280,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Letterbox BGR image and convert to contiguous float32 NCHW ``[0, 1]`` RGB tensor."""
    import cv2

    padded, ratio, pad = letterbox_image(image_bgr, target_size=target_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw[None, ...], ratio, pad


def _unmap_and_clip_boxes(
    boxes_xyxy: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    orig_hw: tuple[int, int],
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    orig_h, orig_w = orig_hw
    pad_x, pad_y = pad
    out = boxes_xyxy.astype(np.float64, copy=True)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad_x) / ratio, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad_y) / ratio, 0.0, float(orig_h))
    return out


def decode_onnx_output(
    raw_output: np.ndarray,
    *,
    decoder_type: str,
    ratio: float,
    pad: tuple[int, int],
    orig_hw: tuple[int, int],
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.7,
    max_det: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode YOLO ONNX output (``yolo_end2end`` or ``yolo_raw_nms``) to pixel ``xyxy`` boxes."""
    arr = np.asarray(raw_output, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 ONNX output, got shape {arr.shape}.")
        arr = arr[0]

    if decoder_type == "yolo_end2end":
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError(f"Expected (K, 6) output for yolo_end2end, got {arr.shape}.")
        keep = arr[:, 4] >= conf_thresh
        filtered = arr[keep]
        if len(filtered) == 0:
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.int64),
            )
        order = np.argsort(-filtered[:, 4], kind="mergesort")[:max_det]
        filtered = filtered[order]
        boxes = _unmap_and_clip_boxes(filtered[:, :4], ratio, pad, orig_hw)
        scores = filtered[:, 4]
        class_ids = filtered[:, 5].astype(np.int64)
        return boxes, scores, class_ids

    if decoder_type == "yolo_raw_nms":
        if arr.ndim != 2 or arr.shape[0] < 5:
            raise ValueError(f"Expected (4+nc, N) output for yolo_raw_nms, got {arr.shape}.")
        preds = arr.T  # (N, 4+nc)
        cls_scores = preds[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1).astype(np.int64)
        scores = cls_scores[np.arange(len(preds)), class_ids]
        keep = scores >= conf_thresh
        if not np.any(keep):
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.int64),
            )
        preds = preds[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        half_w, half_h = w / 2.0, h / 2.0
        boxes_xyxy = np.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], axis=1)

        f_boxes, f_scores, f_cls = fuse_detections_nms(
            boxes_xyxy,
            scores,
            class_ids,
            iou_thresh=iou_thresh,
            skip_box_thr=conf_thresh,
            max_det=max_det,
        )
        unmapped = _unmap_and_clip_boxes(f_boxes, ratio, pad, orig_hw)
        return unmapped, f_scores, f_cls

    raise ValueError(f"Unsupported decoder_type={decoder_type!r}.")


def _register_torch_cuda_dlls() -> None:
    """Expose PyTorch's bundled CUDA/cuDNN DLLs to Windows ONNX Runtime CUDA provider."""
    import torch

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    if hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(str(torch_lib)))
    path_env = os.environ.get("PATH", "")
    if str(torch_lib) not in path_env:
        os.environ["PATH"] = f"{torch_lib}{os.pathsep}{path_env}"


def evaluate_onnx_model(
    onnx_path: Path | str,
    *,
    eval_config_path: Path | str = "configs/eval/default.yaml",
    split: str = "val",
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 500,
    warmup_images: int = 10,
    provider: str = "cuda",
) -> dict[str, Any]:
    """Evaluate a static ONNX YOLO model with ONNX Runtime + ``det_metrics.py`` parity."""
    import cv2
    import onnxruntime as ort
    import torch

    resolved_onnx = paths.resolve_config_path(onnx_path)
    meta = inspect_onnx_model(resolved_onnx)
    decoder_type = meta["decoder_type"]
    if decoder_type == "unknown":
        raise ValueError(f"Could not infer decoder layout from outputs={meta['outputs']}")

    input_shape = meta["inputs"][0]["shape"]
    if len(input_shape) != 4 or not isinstance(input_shape[2], int):
        raise ValueError(f"Expected static 4D input shape (1, 3, H, W), got {input_shape}")
    imgsz = int(input_shape[2])
    input_name = str(meta["inputs"][0]["name"])
    output_name = str(meta["outputs"][0]["name"])

    if provider.lower() == "cuda":
        _register_torch_cuda_dlls()
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider.lower() == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(f"Unsupported provider={provider!r}; expected 'cuda' or 'cpu'.")

    session = ort.InferenceSession(str(resolved_onnx), providers=providers)
    active_providers = session.get_providers()
    if provider.lower() == "cuda" and "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            "Requested CUDAExecutionProvider but ONNX Runtime activated "
            f"{active_providers} (available={ort.get_available_providers()})."
        )

    eval_cfg_path = paths.resolve_config_path(eval_config_path)
    eval_cfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8")) or {}

    split_images_dir = paths.DATASET / "images" / split
    image_paths = sorted(
        p
        for p in split_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {split_images_dir}")

    gt_by_id = load_yolo_ground_truth(
        dataset_dir=paths.DATASET,
        ignored_regions_dir=paths.IGNORED_REGIONS,
        split=split,
    )

    def _run_one(img_path: Path) -> tuple[ImageDetections, float, float, float, float]:
        t0 = time.perf_counter()
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        orig_h, orig_w = bgr.shape[:2]
        tensor, ratio, pad = preprocess_bgr_to_nchw(bgr, target_size=imgsz)
        t1 = time.perf_counter()
        raw_out = session.run([output_name], {input_name: tensor})[0]
        t2 = time.perf_counter()
        boxes, scores, cls_ids = decode_onnx_output(
            raw_out,
            decoder_type=decoder_type,
            ratio=ratio,
            pad=pad,
            orig_hw=(orig_h, orig_w),
            conf_thresh=conf,
            iou_thresh=iou,
            max_det=max_det,
        )
        t3 = time.perf_counter()
        det = ImageDetections(
            image_id=img_path.stem,
            boxes_xyxy=boxes,
            scores=scores,
            class_ids=cls_ids,
        )
        return (
            det,
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            (t3 - t0) * 1000.0,
        )

    warm_n = min(max(0, warmup_images), len(image_paths))
    for p in image_paths[:warm_n]:
        _run_one(p)

    det_by_id: dict[str, ImageDetections] = {}
    pre_ms: list[float] = []
    inf_ms: list[float] = []
    post_ms: list[float] = []
    tot_ms: list[float] = []

    for p in image_paths:
        det, t_pre, t_inf, t_post, t_tot = _run_one(p)
        det_by_id[p.stem] = det
        pre_ms.append(t_pre)
        inf_ms.append(t_inf)
        post_ms.append(t_post)
        tot_ms.append(t_tot)

    tot_arr = np.asarray(tot_ms, dtype=np.float64)
    mean_ms = float(np.mean(tot_arr))
    gpu_name = (
        torch.cuda.get_device_name(0)
        if provider.lower() == "cuda" and torch.cuda.is_available()
        else "cpu"
    )
    latency_stats = {
        "num_images": len(image_paths),
        "warmup_images": warm_n,
        "batch_size": 1,
        "imgsz": imgsz,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(tot_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(tot_arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "stage_ms": {
            "preprocess_ms": round(float(np.mean(pre_ms)), 3),
            "inference_ms": round(float(np.mean(inf_ms)), 3),
            "postprocess_ms": round(float(np.mean(post_ms)), 3),
        },
        "device": provider.lower(),
        "gpu_name": gpu_name,
        "provider": active_providers[0],
    }

    mask_ignored = bool(eval_cfg.get("use_ignored_regions", True))
    metrics = evaluate_detections(
        gt_by_id=gt_by_id,
        det_by_id=det_by_id,
        class_names=list(VisDroneConverter.CLASS_NAMES),
        max_det=max_det,
        use_ignored_regions=mask_ignored,
        ignore_ioa_thresh=float(eval_cfg.get("ignore_ioa_thresh", 0.5)),
        cm_conf=float(eval_cfg.get("cm_conf", 0.25)),
        cm_iou=float(eval_cfg.get("cm_iou", 0.5)),
        operating_confs=eval_cfg.get("operating_confs"),
    )

    run_tag = f"{resolved_onnx.stem}_{split}_onnx_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_dir = paths.RUNS_PROJECT / "eval" / run_tag
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "metrics.json"

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit_hash(),
        "weights": str(resolved_onnx),
        "split": split,
        "split_manifest": _read_split_manifest_meta(),
        "config": {
            "config_path": str(eval_cfg_path),
            "runtime": "onnxruntime",
            "provider": active_providers[0],
            "decoder_type": decoder_type,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "use_ignored_regions": mask_ignored,
        },
        "latency": latency_stats,
        "metrics": metrics,
        "report_path": str(report_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
