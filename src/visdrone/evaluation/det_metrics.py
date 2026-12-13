"""Pure-NumPy COCO-style detection metrics with VisDrone ignored-region masking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visdrone.data.convert import VisDroneConverter

COCO_IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
COCO_RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
COCO_AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, float("inf")),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, float("inf")),
}
TRAFFIC_VEHICLE_CLASSES: tuple[str, ...] = ("car", "van", "truck", "bus", "motor")
VISDRONE_MOT_CLASSES: tuple[str, ...] = ("pedestrian", "car", "van", "truck", "bus")
DEFAULT_OPERATING_CONFS: tuple[float, ...] = (0.10, 0.25, 0.50)


@dataclass(frozen=True)
class ImageDetections:
    """Predicted detections for a single image in pixel ``xyxy`` coordinates."""

    image_id: str
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray


@dataclass(frozen=True)
class ImageGroundTruth:
    """Ground-truth boxes and VisDrone ignored regions for a single image."""

    image_id: str
    width: int
    height: int
    boxes_xyxy: np.ndarray
    class_ids: np.ndarray
    ignored_xyxy: np.ndarray


def box_area_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Compute pixel areas for ``(N, 4)`` ``xyxy`` boxes."""
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float64)
    widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return widths * heights


def _intersection_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise intersection area matrix of shape ``(N, M)``."""
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    return inter_w * inter_h


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape ``(N, M)`` for ``xyxy`` boxes."""
    n_a, n_b = len(boxes_a), len(boxes_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    inter = _intersection_matrix(boxes_a, boxes_b)
    area_a = box_area_xyxy(boxes_a)[:, None]
    area_b = box_area_xyxy(boxes_b)[None, :]
    union = np.maximum(area_a + area_b - inter, 1e-12)
    return inter / union


def compute_ioa_matrix(preds: np.ndarray, ignored: np.ndarray) -> np.ndarray:
    """Compute intersection-over-prediction-area matrix of shape ``(N, K)``."""
    n_p, n_i = len(preds), len(ignored)
    if n_p == 0 or n_i == 0:
        return np.zeros((n_p, n_i), dtype=np.float64)

    inter = _intersection_matrix(preds, ignored)
    pred_area = np.maximum(box_area_xyxy(preds)[:, None], 1e-12)
    return inter / pred_area


def load_yolo_ground_truth(
    dataset_dir: Path,
    ignored_regions_dir: Path | None,
    split: str,
) -> dict[str, ImageGroundTruth]:
    """Load pixel-space YOLO ground truth and optional ignored-region boxes for ``split``."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Split images directory not found: {img_dir}")

    ignored_map: dict[str, list[list[int]]] = {}
    if ignored_regions_dir is not None:
        ignored_file = ignored_regions_dir / f"{split}.json"
        if ignored_file.is_file():
            payload = json.loads(ignored_file.read_text(encoding="utf-8"))
            ignored_map = payload.get("regions", {})

    gt_by_id: dict[str, ImageGroundTruth] = {}
    image_files = sorted(
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for img_path in image_files:
        with Image.open(img_path) as img:
            width, height = img.size

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes_list: list[list[float]] = []
        cls_list: list[int] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = (xc - bw / 2.0) * width
                y1 = (yc - bh / 2.0) * height
                x2 = (xc + bw / 2.0) * width
                y2 = (yc + bh / 2.0) * height
                boxes_list.append([x1, y1, x2, y2])
                cls_list.append(cls_id)

        raw_ignored = ignored_map.get(img_path.stem, [])
        if raw_ignored:
            ign_arr = np.asarray(
                [[l_px, t_px, l_px + w_px, t_px + h_px] for l_px, t_px, w_px, h_px in raw_ignored],
                dtype=np.float64,
            )
        else:
            ign_arr = np.zeros((0, 4), dtype=np.float64)

        boxes_arr = (
            np.asarray(boxes_list, dtype=np.float64)
            if boxes_list
            else np.zeros((0, 4), dtype=np.float64)
        )
        cls_arr = (
            np.asarray(cls_list, dtype=np.int64) if cls_list else np.zeros((0,), dtype=np.int64)
        )

        gt_by_id[img_path.stem] = ImageGroundTruth(
            image_id=img_path.stem,
            width=width,
            height=height,
            boxes_xyxy=boxes_arr,
            class_ids=cls_arr,
            ignored_xyxy=ign_arr,
        )

    return gt_by_id


def _truncate_detections(
    detections: dict[str, ImageDetections],
    max_det: int,
) -> dict[str, ImageDetections]:
    truncated: dict[str, ImageDetections] = {}
    for img_id, det in detections.items():
        if len(det.scores) <= max_det:
            truncated[img_id] = det
            continue
        order = np.argsort(-det.scores, kind="mergesort")[:max_det]
        truncated[img_id] = ImageDetections(
            image_id=det.image_id,
            boxes_xyxy=det.boxes_xyxy[order],
            scores=det.scores[order],
            class_ids=det.class_ids[order],
        )
    return truncated


def _compute_ap_101(
    scores: np.ndarray,
    tp: np.ndarray,
    fp: np.ndarray,
    num_gt: int,
) -> tuple[float, float]:
    if num_gt == 0:
        return float("nan"), float("nan")
    if scores.size == 0:
        return 0.0, 0.0

    order = np.argsort(-scores, kind="mergesort")
    tp_sorted = tp[order]
    fp_sorted = fp[order]

    tp_cum = np.cumsum(tp_sorted, dtype=np.float64)
    fp_cum = np.cumsum(fp_sorted, dtype=np.float64)
    recalls = tp_cum / num_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, np.finfo(np.float64).eps)

    prec_env = np.maximum.accumulate(precisions[::-1])[::-1]
    indices = np.searchsorted(recalls, COCO_RECALL_THRESHOLDS, side="left")
    interpolated = np.where(
        indices < len(prec_env), prec_env[np.minimum(indices, len(prec_env) - 1)], 0.0
    )
    if len(prec_env) == 0:
        interpolated = np.zeros_like(COCO_RECALL_THRESHOLDS)
    ap = float(np.mean(interpolated))
    max_recall = float(recalls[-1])
    return ap, max_recall


def _evaluate_class_area(
    gt_by_id: dict[str, ImageGroundTruth],
    det_by_id: dict[str, ImageDetections],
    class_id: int,
    area_range: tuple[float, float],
    iou_thresholds: np.ndarray,
    use_ignored_regions: bool,
    ignore_ioa_thresh: float,
) -> tuple[np.ndarray, float, int]:
    """Compute AP vector across ``iou_thresholds`` and recall@0.5 for one class and size bucket."""
    area_min, area_max = area_range
    num_thresh = len(iou_thresholds)

    per_img_records: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    total_valid_gt = 0

    for img_id, gt in gt_by_id.items():
        gt_mask = gt.class_ids == class_id
        gt_boxes = gt.boxes_xyxy[gt_mask]
        gt_areas = box_area_xyxy(gt_boxes)
        gt_in_range = (gt_areas >= area_min) & (gt_areas < area_max)
        gt_is_ignored = ~gt_in_range
        total_valid_gt += int(np.sum(gt_in_range))

        det = det_by_id.get(img_id)
        if det is None or det.scores.size == 0:
            continue

        pred_mask = det.class_ids == class_id
        if not np.any(pred_mask):
            continue

        pred_boxes = det.boxes_xyxy[pred_mask]
        pred_scores = det.scores[pred_mask]
        order = np.argsort(-pred_scores, kind="mergesort")
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]

        pred_areas = box_area_xyxy(pred_boxes)
        pred_out_of_range = (pred_areas < area_min) | (pred_areas >= area_max)

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        if use_ignored_regions and gt.ignored_xyxy.size > 0:
            ioa_mat = compute_ioa_matrix(pred_boxes, gt.ignored_xyxy)
            pred_in_ignored = np.max(ioa_mat, axis=1) >= ignore_ioa_thresh
        else:
            pred_in_ignored = np.zeros((len(pred_boxes),), dtype=bool)

        per_img_records.append(
            (pred_scores, iou_mat, gt_is_ignored, pred_in_ignored, pred_out_of_range, gt_boxes)
        )

    if total_valid_gt == 0:
        return np.full((num_thresh,), np.nan, dtype=np.float64), float("nan"), 0

    if not per_img_records:
        return np.zeros((num_thresh,), dtype=np.float64), 0.0, total_valid_gt

    ap_per_thresh = np.zeros((num_thresh,), dtype=np.float64)
    recall_at_50 = 0.0
    min_iou = float(iou_thresholds[0])

    # Pre-split images with zero GT vs. images needing threshold matching.
    base_scores: list[np.ndarray] = []
    base_tp: list[np.ndarray] = []
    base_fp: list[np.ndarray] = []
    sparse_records: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]
    ] = []

    for (
        pred_scores,
        iou_mat,
        gt_is_ignored,
        pred_in_ign,
        pred_out_range,
        gt_boxes,
    ) in per_img_records:
        n_gt = len(gt_boxes)
        if n_gt == 0:
            keep = ~(pred_in_ign | pred_out_range)
            if np.any(keep):
                cnt = int(np.sum(keep))
                base_scores.append(pred_scores[keep])
                base_tp.append(np.zeros((cnt,), dtype=np.float64))
                base_fp.append(np.ones((cnt,), dtype=np.float64))
            continue

        has_cand = np.max(iou_mat, axis=1) >= min_iou
        if not np.all(has_cand):
            non_cand_keep = (~has_cand) & (~(pred_in_ign | pred_out_range))
            if np.any(non_cand_keep):
                cnt = int(np.sum(non_cand_keep))
                base_scores.append(pred_scores[non_cand_keep])
                base_tp.append(np.zeros((cnt,), dtype=np.float64))
                base_fp.append(np.ones((cnt,), dtype=np.float64))

        cand_indices = np.where(has_cand)[0]
        if cand_indices.size > 0:
            # Pre-extract per-candidate sorted GT indices with IoU >= min_iou.
            valid_cands_list: list[list[tuple[int, float]]] = []
            ign_cands_list: list[list[tuple[int, float]]] = []
            for p_idx in cand_indices:
                ious = iou_mat[p_idx]
                hit_gts = np.where(ious >= min_iou)[0]
                hit_gts = hit_gts[np.argsort(-ious[hit_gts])]
                v_list: list[tuple[int, float]] = []
                i_list: list[tuple[int, float]] = []
                for g_idx in hit_gts:
                    g_int = int(g_idx)
                    pair = (g_int, float(ious[g_int]))
                    if gt_is_ignored[g_int]:
                        i_list.append(pair)
                    else:
                        v_list.append(pair)
                valid_cands_list.append(v_list)
                ign_cands_list.append(i_list)

            sparse_records.append(
                (
                    pred_scores[cand_indices],
                    pred_in_ign[cand_indices],
                    pred_out_range[cand_indices],
                    np.asarray([len(cand_indices)], dtype=np.int64),
                    valid_cands_list,
                    ign_cands_list,
                    n_gt,
                )
            )

    for t_idx, iou_thr in enumerate(iou_thresholds):
        thr = float(iou_thr)
        all_scores = list(base_scores)
        all_tp = list(base_tp)
        all_fp = list(base_fp)

        for (
            cand_scores,
            cand_in_ign,
            cand_out_range,
            _,
            valid_cands_list,
            ign_cands_list,
            n_gt,
        ) in sparse_records:
            n_cand = len(cand_scores)
            gt_matched = [False] * n_gt
            tp = np.zeros((n_cand,), dtype=np.float64)
            fp = np.zeros((n_cand,), dtype=np.float64)
            keep = np.ones((n_cand,), dtype=bool)

            for c_idx in range(n_cand):
                matched_valid = False
                matched_ign = False
                for g_int, g_iou in valid_cands_list[c_idx]:
                    if g_iou < thr:
                        break
                    if not gt_matched[g_int]:
                        gt_matched[g_int] = True
                        tp[c_idx] = 1.0
                        matched_valid = True
                        break
                if matched_valid:
                    continue

                for g_int, g_iou in ign_cands_list[c_idx]:
                    if g_iou < thr:
                        break
                    if not gt_matched[g_int]:
                        gt_matched[g_int] = True
                        keep[c_idx] = False
                        matched_ign = True
                        break
                if matched_ign:
                    continue

                if cand_in_ign[c_idx] or cand_out_range[c_idx]:
                    keep[c_idx] = False
                else:
                    fp[c_idx] = 1.0

            if np.any(keep):
                all_scores.append(cand_scores[keep])
                all_tp.append(tp[keep])
                all_fp.append(fp[keep])

        if all_scores:
            cat_scores = np.concatenate(all_scores)
            cat_tp = np.concatenate(all_tp)
            cat_fp = np.concatenate(all_fp)
        else:
            cat_scores = np.zeros((0,), dtype=np.float64)
            cat_tp = np.zeros((0,), dtype=np.float64)
            cat_fp = np.zeros((0,), dtype=np.float64)

        ap, max_rec = _compute_ap_101(cat_scores, cat_tp, cat_fp, total_valid_gt)
        ap_per_thresh[t_idx] = ap
        if t_idx == 0:
            recall_at_50 = max_rec

    return ap_per_thresh, recall_at_50, total_valid_gt


def compute_confusion_matrix(
    gt_by_id: dict[str, ImageGroundTruth],
    det_by_id: dict[str, ImageDetections],
    class_names: list[str],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.5,
    use_ignored_regions: bool = True,
    ignore_ioa_thresh: float = 0.5,
) -> dict[str, Any]:
    """Compute ``(nc+1, nc+1)`` confusion matrix (rows=GT, cols=Pred, last=background)."""
    nc = len(class_names)
    bg_idx = nc
    matrix = np.zeros((nc + 1, nc + 1), dtype=np.int64)

    for img_id, gt in gt_by_id.items():
        det = det_by_id.get(img_id)
        if det is not None and det.scores.size > 0:
            mask = det.scores >= conf_thresh
            pred_boxes = det.boxes_xyxy[mask]
            pred_scores = det.scores[mask]
            pred_classes = det.class_ids[mask]
            order = np.argsort(-pred_scores, kind="mergesort")
            pred_boxes = pred_boxes[order]
            pred_classes = pred_classes[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float64)
            pred_classes = np.zeros((0,), dtype=np.int64)

        n_gt = len(gt.boxes_xyxy)
        n_preds = len(pred_boxes)
        gt_matched = np.zeros((n_gt,), dtype=bool)
        iou_mat = compute_iou_matrix(pred_boxes, gt.boxes_xyxy)

        if use_ignored_regions and gt.ignored_xyxy.size > 0 and n_preds > 0:
            ioa_mat = compute_ioa_matrix(pred_boxes, gt.ignored_xyxy)
            pred_in_ignored = np.max(ioa_mat, axis=1) >= ignore_ioa_thresh
        else:
            pred_in_ignored = np.zeros((n_preds,), dtype=bool)

        for p_idx in range(n_preds):
            pred_cls = int(pred_classes[p_idx])
            if not (0 <= pred_cls < nc):
                continue

            if n_gt > 0:
                ious = iou_mat[p_idx]
                candidates = np.where((~gt_matched) & (ious >= iou_thresh))[0]
                if candidates.size > 0:
                    # Prefer matching same-class GT when ties occur above iou_thresh.
                    same_cls = candidates[gt.class_ids[candidates] == pred_cls]
                    pool = same_cls if same_cls.size > 0 else candidates
                    best_gt = int(pool[np.argmax(ious[pool])])
                    gt_matched[best_gt] = True
                    gt_cls = int(gt.class_ids[best_gt])
                    if 0 <= gt_cls < nc:
                        matrix[gt_cls, pred_cls] += 1
                    continue

            if not pred_in_ignored[p_idx]:
                matrix[bg_idx, pred_cls] += 1

        for g_idx in range(n_gt):
            if not gt_matched[g_idx]:
                gt_cls = int(gt.class_ids[g_idx])
                if 0 <= gt_cls < nc:
                    matrix[gt_cls, bg_idx] += 1

    confusions: list[dict[str, Any]] = []
    for gt_idx in range(nc):
        for pred_idx in range(nc):
            if gt_idx != pred_idx and matrix[gt_idx, pred_idx] > 0:
                confusions.append(
                    {
                        "gt": class_names[gt_idx],
                        "pred": class_names[pred_idx],
                        "count": int(matrix[gt_idx, pred_idx]),
                    }
                )
    confusions.sort(key=lambda item: item["count"], reverse=True)

    return {
        "labels": [*class_names, "background"],
        "matrix": matrix.tolist(),
        "top_class_confusions": confusions[:10],
        "conf_thresh": conf_thresh,
        "iou_thresh": iou_thresh,
    }


def _safe_nanmean(values: list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return None
    return float(np.mean(valid))


def _round_or_none(value: float | None) -> float | None:
    if value is None or np.isnan(value):
        return None
    return round(float(value), 6)


def _pr_f1(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def compute_operating_point_metrics(
    gt_by_id: dict[str, ImageGroundTruth],
    det_by_id: dict[str, ImageDetections],
    class_names: list[str],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.5,
    use_ignored_regions: bool = True,
    ignore_ioa_thresh: float = 0.5,
    subset_names: tuple[str, ...] = TRAFFIC_VEHICLE_CLASSES,
) -> dict[str, Any]:
    """Compute micro-averaged Precision/Recall/F1 at a single score operating point."""
    nc = len(class_names)
    subset_ids = {idx for idx, name in enumerate(class_names) if name in subset_names}

    tp_all = fp_all = fn_all = 0
    tp_sub = fp_sub = fn_sub = 0

    for img_id, gt in gt_by_id.items():
        det = det_by_id.get(img_id)
        if det is not None and det.scores.size > 0:
            keep = det.scores >= conf_thresh
            all_boxes = det.boxes_xyxy[keep]
            all_scores = det.scores[keep]
            all_cls = det.class_ids[keep]
        else:
            all_boxes = np.zeros((0, 4), dtype=np.float64)
            all_scores = np.zeros((0,), dtype=np.float64)
            all_cls = np.zeros((0,), dtype=np.int64)

        for cls_id in range(nc):
            gt_boxes = gt.boxes_xyxy[gt.class_ids == cls_id]
            cls_mask = all_cls == cls_id
            pred_boxes = all_boxes[cls_mask]
            pred_scores = all_scores[cls_mask]

            n_gt = len(gt_boxes)
            n_preds = len(pred_boxes)
            matched = 0
            tp_cls = 0
            fp_cls = 0

            if n_preds > 0:
                order = np.argsort(-pred_scores, kind="mergesort")
                pred_boxes = pred_boxes[order]

                if use_ignored_regions and gt.ignored_xyxy.size > 0:
                    ioa_mat = compute_ioa_matrix(pred_boxes, gt.ignored_xyxy)
                    pred_in_ignored = np.max(ioa_mat, axis=1) >= ignore_ioa_thresh
                else:
                    pred_in_ignored = np.zeros((n_preds,), dtype=bool)

                if n_gt > 0:
                    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
                    gt_used = np.zeros((n_gt,), dtype=bool)
                    for p_idx in range(n_preds):
                        ious = iou_mat[p_idx]
                        candidates = np.where((~gt_used) & (ious >= iou_thresh))[0]
                        if candidates.size > 0:
                            best_gt = int(candidates[np.argmax(ious[candidates])])
                            gt_used[best_gt] = True
                            tp_cls += 1
                            matched += 1
                        elif not pred_in_ignored[p_idx]:
                            fp_cls += 1
                else:
                    fp_cls = int(np.sum(~pred_in_ignored))

            fn_cls = n_gt - matched
            tp_all += tp_cls
            fp_all += fp_cls
            fn_all += fn_cls
            if cls_id in subset_ids:
                tp_sub += tp_cls
                fp_sub += fp_cls
                fn_sub += fn_cls

    return {
        "conf_thresh": float(conf_thresh),
        "iou_thresh": float(iou_thresh),
        **_pr_f1(tp_all, fp_all, fn_all),
        "traffic_vehicles": _pr_f1(tp_sub, fp_sub, fn_sub),
    }


def _summarize_class_subset(
    class_names: list[str],
    subset_names: tuple[str, ...],
    per_class: dict[str, dict[str, Any]],
    bucket_aps_50: dict[str, list[float]],
    bucket_aps_50_95: dict[str, list[float]],
    overall_recalls: list[float],
) -> dict[str, Any]:
    indices = [idx for idx, name in enumerate(class_names) if name in subset_names]
    included = [class_names[idx] for idx in indices]
    return {
        "classes": included,
        "mAP50": _round_or_none(_safe_nanmean([bucket_aps_50["all"][i] for i in indices])),
        "mAP50_95": _round_or_none(_safe_nanmean([bucket_aps_50_95["all"][i] for i in indices])),
        "AP_S": _round_or_none(_safe_nanmean([bucket_aps_50_95["small"][i] for i in indices])),
        "AP_M": _round_or_none(_safe_nanmean([bucket_aps_50_95["medium"][i] for i in indices])),
        "AP_L": _round_or_none(_safe_nanmean([bucket_aps_50_95["large"][i] for i in indices])),
        "recall50": _round_or_none(_safe_nanmean([overall_recalls[i] for i in indices])),
        "total_gt": sum(per_class[name]["gt_count"] for name in included),
    }


def evaluate_detections(
    gt_by_id: dict[str, ImageGroundTruth],
    det_by_id: dict[str, ImageDetections],
    class_names: list[str] | None = None,
    max_det: int = 500,
    use_ignored_regions: bool = True,
    ignore_ioa_thresh: float = 0.5,
    cm_conf: float = 0.25,
    cm_iou: float = 0.5,
    operating_confs: tuple[float, ...] | list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate object detections across overall, subsets, operating points, and confusion."""
    names = class_names or list(VisDroneConverter.CLASS_NAMES)
    op_confs = tuple(DEFAULT_OPERATING_CONFS if operating_confs is None else operating_confs)
    nc = len(names)
    truncated = _truncate_detections(det_by_id, max_det=max_det)

    per_class: dict[str, dict[str, Any]] = {}
    bucket_aps_50_95: dict[str, list[float]] = {k: [] for k in COCO_AREA_RANGES}
    bucket_aps_50: dict[str, list[float]] = {k: [] for k in COCO_AREA_RANGES}
    overall_recalls: list[float] = []

    for cls_id, cls_name in enumerate(names):
        cls_summary: dict[str, Any] = {}
        for area_name, area_range in COCO_AREA_RANGES.items():
            ap_vec, rec50, n_gt = _evaluate_class_area(
                gt_by_id=gt_by_id,
                det_by_id=truncated,
                class_id=cls_id,
                area_range=area_range,
                iou_thresholds=COCO_IOU_THRESHOLDS,
                use_ignored_regions=use_ignored_regions,
                ignore_ioa_thresh=ignore_ioa_thresh,
            )
            ap50 = float(ap_vec[0]) if not np.isnan(ap_vec[0]) else float("nan")
            ap50_95 = float(np.mean(ap_vec)) if not np.isnan(ap_vec[0]) else float("nan")
            bucket_aps_50[area_name].append(ap50)
            bucket_aps_50_95[area_name].append(ap50_95)
            if area_name == "all":
                cls_summary["ap50"] = _round_or_none(ap50)
                cls_summary["ap50_95"] = _round_or_none(ap50_95)
                cls_summary["recall50"] = _round_or_none(rec50)
                cls_summary["gt_count"] = n_gt
                overall_recalls.append(rec50)
        per_class[cls_name] = cls_summary

    all_gt_areas = np.concatenate(
        [box_area_xyxy(gt.boxes_xyxy) for gt in gt_by_id.values()] or [np.zeros((0,))]
    )
    gt_by_size = {
        "small": int(np.sum((all_gt_areas >= 0.0) & (all_gt_areas < 32.0**2))),
        "medium": int(np.sum((all_gt_areas >= 32.0**2) & (all_gt_areas < 96.0**2))),
        "large": int(np.sum(all_gt_areas >= 96.0**2)),
    }

    cm = compute_confusion_matrix(
        gt_by_id=gt_by_id,
        det_by_id=truncated,
        class_names=names,
        conf_thresh=cm_conf,
        iou_thresh=cm_iou,
        use_ignored_regions=use_ignored_regions,
        ignore_ioa_thresh=ignore_ioa_thresh,
    )

    overall = {
        "mAP50": _round_or_none(_safe_nanmean(bucket_aps_50["all"])),
        "mAP50_95": _round_or_none(_safe_nanmean(bucket_aps_50_95["all"])),
        "AP_S": _round_or_none(_safe_nanmean(bucket_aps_50_95["small"])),
        "AP_M": _round_or_none(_safe_nanmean(bucket_aps_50_95["medium"])),
        "AP_L": _round_or_none(_safe_nanmean(bucket_aps_50_95["large"])),
        "AP50_S": _round_or_none(_safe_nanmean(bucket_aps_50["small"])),
        "AP50_M": _round_or_none(_safe_nanmean(bucket_aps_50["medium"])),
        "AP50_L": _round_or_none(_safe_nanmean(bucket_aps_50["large"])),
        "recall50": _round_or_none(_safe_nanmean(overall_recalls)),
        "num_images": len(gt_by_id),
        "total_gt": sum(len(gt.boxes_xyxy) for gt in gt_by_id.values()),
        "total_preds": sum(len(det.scores) for det in truncated.values()),
        "gt_by_size": gt_by_size,
        "num_classes": nc,
    }

    subsets = {
        "traffic_vehicles": _summarize_class_subset(
            class_names=names,
            subset_names=TRAFFIC_VEHICLE_CLASSES,
            per_class=per_class,
            bucket_aps_50=bucket_aps_50,
            bucket_aps_50_95=bucket_aps_50_95,
            overall_recalls=overall_recalls,
        ),
        "mot_5": _summarize_class_subset(
            class_names=names,
            subset_names=VISDRONE_MOT_CLASSES,
            per_class=per_class,
            bucket_aps_50=bucket_aps_50,
            bucket_aps_50_95=bucket_aps_50_95,
            overall_recalls=overall_recalls,
        ),
    }

    operating_points = {
        f"{conf_val:.2f}": compute_operating_point_metrics(
            gt_by_id=gt_by_id,
            det_by_id=truncated,
            class_names=names,
            conf_thresh=float(conf_val),
            iou_thresh=cm_iou,
            use_ignored_regions=use_ignored_regions,
            ignore_ioa_thresh=ignore_ioa_thresh,
        )
        for conf_val in op_confs
    }

    return {
        "overall": overall,
        "subsets": subsets,
        "operating_points": operating_points,
        "per_class": per_class,
        "confusion_matrix": cm,
        "settings": {
            "max_det": max_det,
            "use_ignored_regions": use_ignored_regions,
            "ignore_ioa_thresh": ignore_ioa_thresh,
            "cm_conf": cm_conf,
            "cm_iou": cm_iou,
            "operating_confs": [float(c) for c in op_confs],
        },
    }
