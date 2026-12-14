"""Detector evaluation runner using centralized config, latency timing, and det_metrics."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, replace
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
from visdrone.inference.tiling import collect_tiled_predictions, tiling_config_from_dict
from visdrone.utils import paths
from visdrone.utils.logging import get_git_commit_hash
from visdrone.utils.reproducibility import set_seed

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

SPLIT_MAP = {
    "val": "val",
    "test_dev": "test_dev",
    "test": "test_dev",
}

ULTRALYTICS_SPLIT_MAP = {
    "val": "val",
    "test_dev": "test",
}


def load_eval_config(config_path: Path | str) -> dict[str, Any]:
    """Load an evaluation YAML configuration relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Evaluation config not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _sync_cuda_if_available() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device_info() -> dict[str, str]:
    import torch

    if torch.cuda.is_available():
        return {"device": "cuda", "gpu_name": torch.cuda.get_device_name(0)}
    return {"device": "cpu", "gpu_name": "cpu"}


def collect_ultralytics_predictions(
    model: Any,
    image_paths: list[Path],
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    warmup_images: int = 10,
) -> tuple[dict[str, ImageDetections], dict[str, Any]]:
    """Run batch=1 prediction across ``image_paths`` with warmup and synchronized GPU timing."""
    if not image_paths:
        raise ValueError("Cannot run prediction on empty image list.")

    warmup_count = min(max(0, warmup_images), len(image_paths))
    for img_path in image_paths[:warmup_count]:
        model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
    _sync_cuda_if_available()

    detections: dict[str, ImageDetections] = {}
    latencies_ms: list[float] = []
    stage_samples: dict[str, list[float]] = {
        "preprocess": [],
        "inference": [],
        "postprocess": [],
    }

    for img_path in image_paths:
        _sync_cuda_if_available()
        t0 = time.perf_counter()
        results = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        _sync_cuda_if_available()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        if results:
            speed = getattr(results[0], "speed", None)
            if isinstance(speed, dict):
                for stage in ("preprocess", "inference", "postprocess"):
                    if stage in speed and speed[stage] is not None:
                        stage_samples[stage].append(float(speed[stage]))

        boxes_obj = results[0].boxes if results else None
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float64)
            scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float64)
            cls_ids = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
        else:
            xyxy = np.zeros((0, 4), dtype=np.float64)
            scores = np.zeros((0,), dtype=np.float64)
            cls_ids = np.zeros((0,), dtype=np.int64)

        detections[img_path.stem] = ImageDetections(
            image_id=img_path.stem,
            boxes_xyxy=xyxy,
            scores=scores,
            class_ids=cls_ids,
        )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    stage_ms: dict[str, float] | None = None
    if any(stage_samples.values()):
        stage_ms = {
            f"{stage}_ms": round(float(np.mean(vals)), 3)
            for stage, vals in stage_samples.items()
            if vals
        }

    latency_stats = {
        "num_images": len(image_paths),
        "warmup_images": warmup_count,
        "batch_size": 1,
        "imgsz": imgsz,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "stage_ms": stage_ms,
        **_device_info(),
    }
    return detections, latency_stats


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


def evaluate_detector(
    weights_path: Path | str | None = None,
    config_path: Path | str = "configs/eval/default.yaml",
    split: str | None = None,
    conf: float | None = None,
    imgsz: int | None = None,
    visualize: bool = False,
    compare_ultralytics: bool = False,
    use_ignored_regions: bool | None = None,
    tiled: bool | None = None,
    slice_size: int | None = None,
    overlap_ratio: float | None = None,
    fusion: str | None = None,
    include_full_frame: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a YOLO checkpoint with COCO size buckets, ignored-region masking, and latency."""
    from ultralytics import YOLO

    config = load_eval_config(config_path)
    set_seed(int(config.get("seed", 42)))

    resolved_weights = (
        paths.resolve_config_path(weights_path)
        if weights_path is not None
        else paths.find_latest_weights()
    )
    if not resolved_weights.exists():
        raise FileNotFoundError(f"Weights not found: {resolved_weights}")

    requested_split = split or str(config.get("split", "val"))
    if requested_split not in SPLIT_MAP:
        raise ValueError(
            f"Unsupported split {requested_split!r}; expected one of {sorted(SPLIT_MAP)}."
        )
    split_subdir = SPLIT_MAP[requested_split]

    conf_threshold = float(conf) if conf is not None else float(config["conf"])
    eval_iou = float(config.get("iou", 0.7))
    eval_max_det = int(config.get("max_det", 500))
    eval_imgsz = int(imgsz) if imgsz is not None else int(config["imgsz"])
    mask_ignored = (
        bool(use_ignored_regions)
        if use_ignored_regions is not None
        else bool(config.get("use_ignored_regions", True))
    )
    ignore_ioa_thresh = float(config.get("ignore_ioa_thresh", 0.5))
    cm_conf = float(config.get("cm_conf", 0.25))
    cm_iou = float(config.get("cm_iou", 0.5))
    warmup_images = int(config.get("warmup_images", 10))
    base_tiling = tiling_config_from_dict(config.get("tiling"))
    tiling_cfg = replace(
        base_tiling,
        enabled=base_tiling.enabled if tiled is None else bool(tiled),
        slice_size=base_tiling.slice_size if slice_size is None else int(slice_size),
        overlap_ratio=base_tiling.overlap_ratio if overlap_ratio is None else float(overlap_ratio),
        fusion=base_tiling.fusion if fusion is None else str(fusion).lower(),
        include_full_frame=(
            base_tiling.include_full_frame
            if include_full_frame is None
            else bool(include_full_frame)
        ),
    )

    split_images_dir = paths.DATASET / "images" / split_subdir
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
        split=split_subdir,
    )

    model = YOLO(str(resolved_weights))
    if tiling_cfg.enabled:
        det_by_id, latency_stats = collect_tiled_predictions(
            model=model,
            image_paths=image_paths,
            tiling_cfg=tiling_cfg,
            imgsz=eval_imgsz,
            conf=conf_threshold,
            iou=eval_iou,
            max_det=eval_max_det,
            warmup_images=warmup_images,
        )
    else:
        det_by_id, latency_stats = collect_ultralytics_predictions(
            model=model,
            image_paths=image_paths,
            imgsz=eval_imgsz,
            conf=conf_threshold,
            iou=eval_iou,
            max_det=eval_max_det,
            warmup_images=warmup_images,
        )

    metrics = evaluate_detections(
        gt_by_id=gt_by_id,
        det_by_id=det_by_id,
        class_names=list(VisDroneConverter.CLASS_NAMES),
        max_det=eval_max_det,
        use_ignored_regions=mask_ignored,
        ignore_ioa_thresh=ignore_ioa_thresh,
        cm_conf=cm_conf,
        cm_iou=cm_iou,
        operating_confs=config.get("operating_confs"),
    )

    unmasked_summary: dict[str, Any] | None = None
    if mask_ignored:
        unmasked_full = evaluate_detections(
            gt_by_id=gt_by_id,
            det_by_id=det_by_id,
            class_names=list(VisDroneConverter.CLASS_NAMES),
            max_det=eval_max_det,
            use_ignored_regions=False,
            ignore_ioa_thresh=ignore_ioa_thresh,
            cm_conf=cm_conf,
            cm_iou=cm_iou,
        )
        unmasked_summary = {
            k: unmasked_full["overall"][k]
            for k in ("mAP50", "mAP50_95", "AP_S", "AP_M", "AP_L", "recall50")
        }

    ultralytics_crosscheck: dict[str, Any] | None = None
    if compare_ultralytics:
        template_yaml = paths.resolve_config_path(config["data_yaml"])
        runtime_data_yaml = paths.write_ultralytics_data_yaml(template_path=template_yaml)
        ultra_metrics = model.val(
            data=str(runtime_data_yaml),
            split=ULTRALYTICS_SPLIT_MAP[split_subdir],
            imgsz=eval_imgsz,
            batch=int(config.get("batch", 4)),
            conf=conf_threshold,
            iou=eval_iou,
            max_det=eval_max_det,
            plots=False,
            save_json=False,
            verbose=False,
        )
        ultralytics_crosscheck = {
            "mAP50": round(float(ultra_metrics.box.map50), 6),
            "mAP50_95": round(float(ultra_metrics.box.map), 6),
            "precision": round(float(ultra_metrics.box.mp), 6),
            "recall": round(float(ultra_metrics.box.mr), 6),
        }

    if visualize:
        n_samples = min(int(config.get("visualize_count", 10)), len(image_paths))
        sample_images = random.sample(image_paths, n_samples)
        output_dir = paths.PREDICTIONS
        paths.ensure_dirs(output_dir)
        for img_path in sample_images:
            model.predict(
                source=str(img_path),
                imgsz=eval_imgsz,
                conf=conf_threshold,
                iou=eval_iou,
                max_det=eval_max_det,
                save=True,
                project=str(output_dir),
                name="visualizations",
                exist_ok=True,
                verbose=False,
            )

    mode_suffix = "_tiled" if tiling_cfg.enabled else ""
    run_tag = (
        f"{resolved_weights.parent.parent.name}_{split_subdir}{mode_suffix}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    report_dir = paths.RUNS_PROJECT / "eval" / run_tag
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "metrics.json"

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit_hash(),
        "weights": str(resolved_weights),
        "split": split_subdir,
        "split_manifest": _read_split_manifest_meta(),
        "config": {
            "config_path": str(paths.resolve_config_path(config_path)),
            "imgsz": eval_imgsz,
            "conf": conf_threshold,
            "iou": eval_iou,
            "max_det": eval_max_det,
            "use_ignored_regions": mask_ignored,
            "ignore_ioa_thresh": ignore_ioa_thresh,
            "cm_conf": cm_conf,
            "cm_iou": cm_iou,
            "tiling": asdict(tiling_cfg),
        },
        "latency": latency_stats,
        "metrics": metrics,
        "unmasked_summary": unmasked_summary,
        "ultralytics_crosscheck": ultralytics_crosscheck,
        "report_path": str(report_path),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_predictions_json(
    predictions_json: Path | str,
    *,
    config_path: Path | str = "configs/eval/default.yaml",
    split: str = "val",
    tag: str | None = None,
    use_ignored_regions: bool | None = None,
    dataset_dir: Path | str | None = None,
    ignored_regions_dir: Path | str | None = None,
    output_eval_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Score C++ TensorRT ``visdrone_infer_cli`` JSON detections via ``det_metrics.py``."""
    pred_file = paths.resolve_config_path(predictions_json)
    if not pred_file.is_file():
        raise FileNotFoundError(f"Predictions JSON not found: {pred_file}")

    requested_split = split.lower()
    if requested_split not in SPLIT_MAP:
        raise ValueError(
            f"Unsupported split {requested_split!r}; expected one of {sorted(SPLIT_MAP)}."
        )
    split_subdir = SPLIT_MAP[requested_split]

    payload = json.loads(pred_file.read_text(encoding="utf-8"))
    eval_cfg = load_eval_config(config_path)

    ds_root = paths.resolve_config_path(dataset_dir) if dataset_dir is not None else paths.DATASET
    ign_root = (
        paths.resolve_config_path(ignored_regions_dir)
        if ignored_regions_dir is not None
        else paths.IGNORED_REGIONS
    )
    gt_by_id = load_yolo_ground_truth(
        dataset_dir=ds_root,
        ignored_regions_dir=ign_root,
        split=split_subdir,
    )

    det_by_id: dict[str, ImageDetections] = {}
    for img_id, item in (payload.get("detections") or {}).items():
        det_by_id[img_id] = ImageDetections(
            image_id=img_id,
            boxes_xyxy=np.asarray(item.get("boxes_xyxy", []), dtype=np.float64).reshape(-1, 4),
            scores=np.asarray(item.get("scores", []), dtype=np.float64).reshape(-1),
            class_ids=np.asarray(item.get("class_ids", []), dtype=np.int64).reshape(-1),
        )

    mask_ignored = (
        bool(use_ignored_regions)
        if use_ignored_regions is not None
        else bool(eval_cfg.get("use_ignored_regions", True))
    )
    eval_max_det = int(payload.get("max_det", eval_cfg.get("max_det", 500)))
    ignore_ioa_thresh = float(eval_cfg.get("ignore_ioa_thresh", 0.5))
    cm_conf = float(eval_cfg.get("cm_conf", 0.25))
    cm_iou = float(eval_cfg.get("cm_iou", 0.5))

    metrics = evaluate_detections(
        gt_by_id=gt_by_id,
        det_by_id=det_by_id,
        class_names=list(VisDroneConverter.CLASS_NAMES),
        max_det=eval_max_det,
        use_ignored_regions=mask_ignored,
        ignore_ioa_thresh=ignore_ioa_thresh,
        cm_conf=cm_conf,
        cm_iou=cm_iou,
        operating_confs=eval_cfg.get("operating_confs"),
    )

    precision = str(payload.get("precision", "fp16")).lower()
    engine_path = str(payload.get("engine", pred_file))
    run_prefix = tag or Path(engine_path).stem
    run_tag = (
        f"{run_prefix}_{split_subdir}_trt_{precision}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    eval_base = (
        paths.resolve_config_path(output_eval_dir)
        if output_eval_dir is not None
        else paths.RUNS_PROJECT / "eval"
    )
    report_dir = eval_base / run_tag
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "metrics.json"

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit_hash(),
        "weights": engine_path,
        "split": split_subdir,
        "split_manifest": _read_split_manifest_meta(),
        "config": {
            "config_path": str(paths.resolve_config_path(config_path)),
            "runtime": str(payload.get("runtime", "tensorrt")),
            "precision": precision,
            "decoder_type": str(payload.get("decoder_type", "unknown")),
            "imgsz": int(payload.get("imgsz", eval_cfg.get("imgsz", 1280))),
            "conf": float(payload.get("conf", eval_cfg.get("conf", 0.001))),
            "iou": float(payload.get("iou", eval_cfg.get("iou", 0.7))),
            "max_det": eval_max_det,
            "use_ignored_regions": mask_ignored,
            "predictions_json": str(pred_file),
        },
        "latency": payload.get("latency") or {},
        "metrics": metrics,
        "report_path": str(report_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
