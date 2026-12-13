"""SAHI-style tiled inference and Weighted Boxes Fusion (WBF) / NMS merging."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visdrone.evaluation.det_metrics import (
    ImageDetections,
    _intersection_matrix,
    box_area_xyxy,
    compute_iou_matrix,
)


@dataclass(frozen=True)
class TileBox:
    """Pixel-space crop window inside an image."""

    x0: int
    y0: int
    x1: int
    y1: int
    is_full_frame: bool = False


@dataclass(frozen=True)
class TilingConfig:
    """Configuration for overlapping tiled inference and box fusion."""

    enabled: bool = False
    slice_size: int = 640
    overlap_ratio: float = 0.2
    fusion: str = "wbf"
    fusion_iou: float = 0.55
    ios_thresh: float = 0.0
    skip_box_thr: float = 0.001
    include_full_frame: bool = True
    full_frame_weight: float = 1.0
    tile_weight: float = 1.0
    tile_batch_size: int = 8


def tiling_config_from_dict(raw: dict[str, Any] | None) -> TilingConfig:
    """Construct a validated :class:`TilingConfig` from an optional YAML mapping."""
    cfg = raw or {}
    return TilingConfig(
        enabled=bool(cfg.get("enabled", False)),
        slice_size=int(cfg.get("slice_size", 640)),
        overlap_ratio=float(cfg.get("overlap_ratio", 0.2)),
        fusion=str(cfg.get("fusion", "wbf")).lower(),
        fusion_iou=float(cfg.get("fusion_iou", 0.55)),
        ios_thresh=float(cfg.get("ios_thresh", 0.0)),
        skip_box_thr=float(cfg.get("skip_box_thr", 0.001)),
        include_full_frame=bool(cfg.get("include_full_frame", True)),
        full_frame_weight=float(cfg.get("full_frame_weight", 1.0)),
        tile_weight=float(cfg.get("tile_weight", 1.0)),
        tile_batch_size=max(1, int(cfg.get("tile_batch_size", 8))),
    )


def _axis_starts(length: int, slice_size: int, overlap_ratio: float) -> list[int]:
    """Compute 1D tile start coordinates guaranteeing full coverage without edge slivers."""
    if length <= slice_size:
        return [0]

    stride = max(1, round(slice_size * (1.0 - overlap_ratio)))
    starts: list[int] = []
    pos = 0
    while pos + slice_size < length:
        starts.append(pos)
        pos += stride

    last_start = length - slice_size
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def compute_tile_grid(
    width: int,
    height: int,
    slice_size: int = 640,
    overlap_ratio: float = 0.2,
    *,
    include_full_frame: bool = False,
) -> list[TileBox]:
    """Build deterministic overlapping square tiles covering the full ``(width, height)`` image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    if slice_size <= 0:
        raise ValueError(f"slice_size must be positive, got {slice_size}.")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(f"overlap_ratio must lie in [0.0, 1.0), got {overlap_ratio}.")

    xs = _axis_starts(width, slice_size, overlap_ratio)
    ys = _axis_starts(height, slice_size, overlap_ratio)

    tiles = [
        TileBox(
            x0=x0,
            y0=y0,
            x1=min(width, x0 + slice_size),
            y1=min(height, y0 + slice_size),
            is_full_frame=False,
        )
        for y0 in ys
        for x0 in xs
    ]

    if include_full_frame:
        already_full = (
            len(tiles) == 1
            and tiles[0].x0 == 0
            and tiles[0].y0 == 0
            and tiles[0].x1 == width
            and tiles[0].y1 == height
        )
        if not already_full:
            tiles.append(TileBox(0, 0, width, height, is_full_frame=True))

    return tiles


def remap_tile_boxes(
    boxes_xyxy: np.ndarray,
    tile: TileBox,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """Shift tile-local ``xyxy`` boxes to global image coordinates and clamp to bounds."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float64)

    offset = np.array([tile.x0, tile.y0, tile.x0, tile.y0], dtype=np.float64)
    shifted = boxes + offset
    shifted[:, 0::2] = np.clip(shifted[:, 0::2], 0.0, float(img_width))
    shifted[:, 1::2] = np.clip(shifted[:, 1::2], 0.0, float(img_height))
    return shifted


def _suppress_contained_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    ios_thresh: float,
) -> np.ndarray:
    """Return boolean keep mask suppressing smaller lower-scoring boxes contained inside others."""
    n = len(boxes)
    if n <= 1 or ios_thresh <= 0.0:
        return np.ones((n,), dtype=bool)

    order = np.argsort(-scores, kind="mergesort")
    ordered_boxes = boxes[order]
    areas = box_area_xyxy(ordered_boxes)
    inter = _intersection_matrix(ordered_boxes, ordered_boxes)

    suppressed = np.zeros((n,), dtype=bool)
    for i in range(n):
        if suppressed[i]:
            continue
        for j in range(i + 1, n):
            if suppressed[j]:
                continue
            if areas[j] <= areas[i]:
                ios = inter[i, j] / max(float(areas[j]), 1e-12)
                if ios >= ios_thresh:
                    suppressed[j] = True

    keep_mask = np.zeros((n,), dtype=bool)
    keep_mask[order[~suppressed]] = True
    return keep_mask


def fuse_detections_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    iou_thresh: float = 0.55,
    skip_box_thr: float = 0.001,
    max_det: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply class-wise greedy NMS fusion across remapped detections."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    cls = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    if not (len(boxes) == len(sc) == len(cls)):
        raise ValueError("boxes_xyxy, scores, and class_ids must have identical length.")

    keep_thr = sc >= skip_box_thr
    boxes, sc, cls = boxes[keep_thr], sc[keep_thr], cls[keep_thr]
    if len(sc) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )

    out_boxes: list[np.ndarray] = []
    out_scores: list[np.ndarray] = []
    out_cls: list[np.ndarray] = []

    for cls_id in np.unique(cls):
        mask = cls == cls_id
        cls_boxes = boxes[mask]
        cls_scores = sc[mask]
        order = np.argsort(-cls_scores, kind="mergesort")
        cls_boxes = cls_boxes[order]
        cls_scores = cls_scores[order]

        kept_indices: list[int] = []
        suppressed = np.zeros((len(cls_boxes),), dtype=bool)
        iou_mat = compute_iou_matrix(cls_boxes, cls_boxes)

        for i in range(len(cls_boxes)):
            if suppressed[i]:
                continue
            kept_indices.append(i)
            suppressed |= iou_mat[i] >= iou_thresh

        out_boxes.append(cls_boxes[kept_indices])
        out_scores.append(cls_scores[kept_indices])
        out_cls.append(np.full((len(kept_indices),), cls_id, dtype=np.int64))

    merged_boxes = np.concatenate(out_boxes, axis=0)
    merged_scores = np.concatenate(out_scores, axis=0)
    merged_cls = np.concatenate(out_cls, axis=0)

    final_order = np.argsort(-merged_scores, kind="mergesort")[:max_det]
    return merged_boxes[final_order], merged_scores[final_order], merged_cls[final_order]


def fuse_detections_wbf(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    iou_thresh: float = 0.55,
    skip_box_thr: float = 0.001,
    max_det: int = 500,
    box_weights: np.ndarray | None = None,
    ios_thresh: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse overlapping detections per class using confidence-weighted box averaging.

    Cluster scores are averaged over contributing detections (``sum(w_i * s_i) / sum(w_i)``)
    rather than divided by total tile count so non-overlapping objects retain calibrated scores.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    cls = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    if not (len(boxes) == len(sc) == len(cls)):
        raise ValueError("boxes_xyxy, scores, and class_ids must have identical length.")

    weights = (
        np.ones((len(boxes),), dtype=np.float64)
        if box_weights is None
        else np.asarray(box_weights, dtype=np.float64).reshape(-1)
    )
    if len(weights) != len(boxes):
        raise ValueError("box_weights must match boxes_xyxy length.")

    keep_thr = (sc >= skip_box_thr) & (weights > 0.0)
    boxes, sc, cls, weights = boxes[keep_thr], sc[keep_thr], cls[keep_thr], weights[keep_thr]
    if len(sc) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )

    out_boxes: list[np.ndarray] = []
    out_scores: list[np.ndarray] = []
    out_cls: list[np.ndarray] = []

    for cls_id in np.unique(cls):
        mask = cls == cls_id
        c_boxes = boxes[mask]
        c_scores = sc[mask]
        c_weights = weights[mask]

        order = np.argsort(-c_scores, kind="mergesort")
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]
        c_weights = c_weights[order]

        cluster_boxes: list[np.ndarray] = []
        cluster_scores: list[float] = []
        cluster_ws: list[float] = []
        cluster_w_sum: list[float] = []

        for box, score, weight in zip(c_boxes, c_scores, c_weights, strict=True):
            if not cluster_boxes:
                cluster_boxes.append(box.copy())
                cluster_scores.append(float(score))
                cluster_ws.append(float(weight * score))
                cluster_w_sum.append(float(weight))
                continue

            ious = compute_iou_matrix(
                box.reshape(1, 4),
                np.asarray(cluster_boxes, dtype=np.float64),
            )[0]
            best_idx = int(np.argmax(ious))

            if float(ious[best_idx]) >= iou_thresh:
                old_ws = cluster_ws[best_idx]
                add_ws = float(weight * score)
                new_ws = old_ws + add_ws
                if new_ws > 0.0:
                    cluster_boxes[best_idx] = (
                        cluster_boxes[best_idx] * old_ws + box * add_ws
                    ) / new_ws

                old_w = cluster_w_sum[best_idx]
                new_w = old_w + float(weight)
                cluster_scores[best_idx] = (cluster_scores[best_idx] * old_w + add_ws) / new_w
                cluster_ws[best_idx] = new_ws
                cluster_w_sum[best_idx] = new_w
            else:
                cluster_boxes.append(box.copy())
                cluster_scores.append(float(score))
                cluster_ws.append(float(weight * score))
                cluster_w_sum.append(float(weight))

        cls_boxes_arr = np.asarray(cluster_boxes, dtype=np.float64)
        cls_scores_arr = np.asarray(cluster_scores, dtype=np.float64)
        if ios_thresh > 0.0 and len(cls_boxes_arr) > 1:
            keep_ios = _suppress_contained_boxes(cls_boxes_arr, cls_scores_arr, ios_thresh)
            cls_boxes_arr = cls_boxes_arr[keep_ios]
            cls_scores_arr = cls_scores_arr[keep_ios]

        out_boxes.append(cls_boxes_arr)
        out_scores.append(cls_scores_arr)
        out_cls.append(np.full((len(cls_boxes_arr),), cls_id, dtype=np.int64))

    merged_boxes = np.concatenate(out_boxes, axis=0)
    merged_scores = np.concatenate(out_scores, axis=0)
    merged_cls = np.concatenate(out_cls, axis=0)

    final_order = np.argsort(-merged_scores, kind="mergesort")[:max_det]
    return merged_boxes[final_order], merged_scores[final_order], merged_cls[final_order]


def fuse_tile_detections(
    image_id: str,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    mode: str = "wbf",
    iou_thresh: float = 0.55,
    skip_box_thr: float = 0.001,
    max_det: int = 500,
    box_weights: np.ndarray | None = None,
    ios_thresh: float = 0.0,
) -> ImageDetections:
    """Fuse remapped tile detections using ``'wbf'`` or ``'nms'`` into :class:`ImageDetections`."""
    normalized = mode.lower()
    if normalized == "wbf":
        f_boxes, f_scores, f_cls = fuse_detections_wbf(
            boxes_xyxy,
            scores,
            class_ids,
            iou_thresh=iou_thresh,
            skip_box_thr=skip_box_thr,
            max_det=max_det,
            box_weights=box_weights,
            ios_thresh=ios_thresh,
        )
    elif normalized == "nms":
        f_boxes, f_scores, f_cls = fuse_detections_nms(
            boxes_xyxy,
            scores,
            class_ids,
            iou_thresh=iou_thresh,
            skip_box_thr=skip_box_thr,
            max_det=max_det,
        )
    else:
        raise ValueError(f"Unsupported fusion mode {mode!r}; expected 'wbf' or 'nms'.")

    return ImageDetections(
        image_id=image_id,
        boxes_xyxy=f_boxes,
        scores=f_scores,
        class_ids=f_cls,
    )


def _sync_cuda_if_available() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device_info() -> dict[str, str]:
    import torch

    if torch.cuda.is_available():
        return {"device": "cuda", "gpu_name": torch.cuda.get_device_name(0)}
    return {"device": "cpu", "gpu_name": "cpu"}


def _extract_result_boxes(res: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes_obj = getattr(res, "boxes", None)
    if boxes_obj is None or len(boxes_obj) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float64)
    scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float64)
    cls_ids = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
    return xyxy, scores, cls_ids


def _predict_single_tiled_image(
    model: Any,
    img_path: Path,
    *,
    tiling_cfg: TilingConfig,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
) -> tuple[ImageDetections, int]:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    img_w, img_h = rgb.size

    tiles = compute_tile_grid(
        width=img_w,
        height=img_h,
        slice_size=tiling_cfg.slice_size,
        overlap_ratio=tiling_cfg.overlap_ratio,
        include_full_frame=tiling_cfg.include_full_frame,
    )
    crop_tiles = [t for t in tiles if not t.is_full_frame]
    full_tiles = [t for t in tiles if t.is_full_frame]

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    batch_size = max(1, tiling_cfg.tile_batch_size)
    for start in range(0, len(crop_tiles), batch_size):
        chunk = crop_tiles[start : start + batch_size]
        crops = [rgb.crop((t.x0, t.y0, t.x1, t.y1)) for t in chunk]
        results = model.predict(
            source=crops,
            imgsz=tiling_cfg.slice_size,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        for tile, res in zip(chunk, results, strict=True):
            xyxy, scores, cls_ids = _extract_result_boxes(res)
            if len(scores) == 0:
                continue
            all_boxes.append(remap_tile_boxes(xyxy, tile, img_w, img_h))
            all_scores.append(scores)
            all_cls.append(cls_ids)
            all_weights.append(np.full((len(scores),), tiling_cfg.tile_weight, dtype=np.float64))

    for tile in full_tiles:
        results = model.predict(
            source=rgb,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        if results:
            xyxy, scores, cls_ids = _extract_result_boxes(results[0])
            if len(scores) > 0:
                all_boxes.append(remap_tile_boxes(xyxy, tile, img_w, img_h))
                all_scores.append(scores)
                all_cls.append(cls_ids)
                all_weights.append(
                    np.full((len(scores),), tiling_cfg.full_frame_weight, dtype=np.float64)
                )

    if not all_boxes:
        return (
            ImageDetections(
                image_id=img_path.stem,
                boxes_xyxy=np.zeros((0, 4), dtype=np.float64),
                scores=np.zeros((0,), dtype=np.float64),
                class_ids=np.zeros((0,), dtype=np.int64),
            ),
            len(tiles),
        )

    fused = fuse_tile_detections(
        image_id=img_path.stem,
        boxes_xyxy=np.concatenate(all_boxes, axis=0),
        scores=np.concatenate(all_scores, axis=0),
        class_ids=np.concatenate(all_cls, axis=0),
        mode=tiling_cfg.fusion,
        iou_thresh=tiling_cfg.fusion_iou,
        skip_box_thr=max(float(conf), float(tiling_cfg.skip_box_thr)),
        max_det=max_det,
        box_weights=np.concatenate(all_weights, axis=0),
        ios_thresh=tiling_cfg.ios_thresh,
    )
    return fused, len(tiles)


def collect_tiled_predictions(
    model: Any,
    image_paths: list[Path],
    *,
    tiling_cfg: TilingConfig,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    warmup_images: int = 10,
) -> tuple[dict[str, ImageDetections], dict[str, Any]]:
    """Run SAHI-style tiled inference across ``image_paths`` with synchronized timing."""
    if not image_paths:
        raise ValueError("Cannot run tiled prediction on empty image list.")

    warmup_count = min(max(0, warmup_images), len(image_paths))
    for img_path in image_paths[:warmup_count]:
        _predict_single_tiled_image(
            model,
            img_path,
            tiling_cfg=tiling_cfg,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
        )
    _sync_cuda_if_available()

    detections: dict[str, ImageDetections] = {}
    latencies_ms: list[float] = []
    tile_counts: list[int] = []

    for img_path in image_paths:
        _sync_cuda_if_available()
        t0 = time.perf_counter()
        det, n_tiles = _predict_single_tiled_image(
            model,
            img_path,
            tiling_cfg=tiling_cfg,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
        )
        _sync_cuda_if_available()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        tile_counts.append(n_tiles)
        detections[img_path.stem] = det

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    latency_stats = {
        "num_images": len(image_paths),
        "warmup_images": warmup_count,
        "batch_size": 1,
        "imgsz": imgsz,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "stage_ms": None,
        "avg_tiles_per_image": round(float(np.mean(tile_counts)), 2),
        "tiling": asdict(tiling_cfg),
        **_device_info(),
    }
    return detections, latency_stats
