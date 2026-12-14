"""Pure-NumPy VisDrone Multi-Object Tracking metrics (MOTA, IDF1, HOTA) and CMC ablation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from visdrone.data.convert import VisDroneConverter
from visdrone.evaluation.det_metrics import (
    TRAFFIC_VEHICLE_CLASSES,
    VISDRONE_MOT_CLASSES,
    compute_ioa_matrix,
    compute_iou_matrix,
)

HOTA_ALPHA_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 2)
MOT_SLICE_CLASSES: dict[str, tuple[str, ...]] = {
    "all_10": tuple(VisDroneConverter.CLASS_NAMES),
    "mot_5": VISDRONE_MOT_CLASSES,
    "traffic_vehicles": TRAFFIC_VEHICLE_CLASSES,
}
_FORBIDDEN_COST = 1e9


@dataclass(frozen=True)
class MotFrameData:
    """Ground-truth or tracked detections for a single video frame."""

    frame_id: int
    boxes_xyxy: np.ndarray
    track_ids: np.ndarray
    class_ids: np.ndarray
    scores: np.ndarray
    ignored_xyxy: np.ndarray


@dataclass(frozen=True)
class MotSequenceData:
    """Loaded frame-indexed tracking boxes and ignored regions for one video sequence."""

    name: str
    frames: dict[int, MotFrameData]


def _hungarian_min_cols(cost: np.ndarray) -> np.ndarray:
    """Solve rectangular minimum-cost assignment for ``n <= m`` in O(n^2 m)."""
    n, m = cost.shape
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            cur = cost[i0 - 1, :] - u[i0] - v[1:]
            mask_unused = ~used[1:]
            better = mask_unused & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0

            unused_vals = np.where(mask_unused, minv[1:], np.inf)
            best_idx = int(np.argmin(unused_vals))
            delta = float(unused_vals[best_idx])
            j1 = best_idx + 1

            used_idx = np.flatnonzero(used)
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.full(n, -1, dtype=np.int64)
    for j in range(1, m + 1):
        if p[j] > 0:
            row_to_col[int(p[j]) - 1] = j - 1
    return row_to_col


def linear_sum_assignment_np(
    cost_matrix: np.ndarray,
    max_cost: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve minimum-cost bipartite matching with optional ``max_cost`` gating."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    if max_cost is not None:
        valid_mask = np.isfinite(cost) & (cost <= max_cost + 1e-12)
    else:
        valid_mask = np.isfinite(cost)

    if not np.any(valid_mask):
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    # Exact bipartite reduction when edges outside max_cost are forbidden:
    # strip isolated 1-to-1 edges and zero-degree vertices before running O(n^3) Hungarian.
    row_out: list[int] = []
    col_out: list[int] = []
    if max_cost is not None:
        row_deg = valid_mask.sum(axis=1)
        col_deg = valid_mask.sum(axis=0)
        deg1_rows = np.flatnonzero(row_deg == 1)
        if len(deg1_rows) > 0:
            deg1_cols = np.argmax(valid_mask[deg1_rows], axis=1)
            iso_mask = col_deg[deg1_cols] == 1
            iso_rows = deg1_rows[iso_mask]
            iso_cols = deg1_cols[iso_mask]
            if len(iso_rows) > 0:
                row_out.extend(iso_rows.tolist())
                col_out.extend(iso_cols.tolist())
                keep_r = np.ones(cost.shape[0], dtype=bool)
                keep_c = np.ones(cost.shape[1], dtype=bool)
                keep_r[iso_rows] = False
                keep_c[iso_cols] = False
            else:
                keep_r = row_deg > 0
                keep_c = col_deg > 0
        else:
            keep_r = row_deg > 0
            keep_c = col_deg > 0

        if len(row_out) > 0:
            sub_valid = valid_mask[keep_r][:, keep_c]
            active_rows = np.flatnonzero(keep_r)[sub_valid.sum(axis=1) > 0]
            active_cols = np.flatnonzero(keep_c)[sub_valid.sum(axis=0) > 0]
        else:
            active_rows = np.flatnonzero(keep_r)
            active_cols = np.flatnonzero(keep_c)
    else:
        active_rows = np.arange(cost.shape[0], dtype=np.int64)
        active_cols = np.arange(cost.shape[1], dtype=np.int64)

    if len(active_rows) > 0 and len(active_cols) > 0:
        sub_cost = cost[np.ix_(active_rows, active_cols)]
        sub_valid = valid_mask[np.ix_(active_rows, active_cols)]
        sanitized = np.where(sub_valid, sub_cost, _FORBIDDEN_COST)
        transposed = len(active_rows) > len(active_cols)
        work = sanitized.T if transposed else sanitized
        assign = _hungarian_min_cols(work)

        for i, j in enumerate(assign):
            if j < 0:
                continue
            sr, sc = (int(j), i) if transposed else (i, int(j))
            if sub_valid[sr, sc]:
                row_out.append(int(active_rows[sr]))
                col_out.append(int(active_cols[sc]))

    return np.asarray(row_out, dtype=np.int64), np.asarray(col_out, dtype=np.int64)


def load_visdrone_mot_file(path: Path, is_gt: bool = True) -> MotSequenceData:
    """Parse one VisDrone 10-column MOT text file into frame-indexed arrays."""
    if not path.is_file():
        raise FileNotFoundError(f"VisDrone MOT file not found: {path}")

    boxes_by_f: dict[int, list[list[float]]] = defaultdict(list)
    ids_by_f: dict[int, list[int]] = defaultdict(list)
    cls_by_f: dict[int, list[int]] = defaultdict(list)
    scores_by_f: dict[int, list[float]] = defaultdict(list)
    ignored_by_f: dict[int, list[list[float]]] = defaultdict(list)

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 8:
            continue
        try:
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            left = float(parts[2])
            top = float(parts[3])
            width = float(parts[4])
            height = float(parts[5])
            score = float(parts[6])
            vis_cat = int(float(parts[7]))
        except ValueError:
            continue

        if frame_id < 1 or width <= 0.0 or height <= 0.0:
            continue

        xyxy = [left, top, left + width, top + height]
        if is_gt and (vis_cat == 0 or score <= 0.0):
            ignored_by_f[frame_id].append(xyxy)
            continue

        cls_idx = VisDroneConverter.CLASS_MAPPING.get(vis_cat)
        if cls_idx is None:
            continue

        boxes_by_f[frame_id].append(xyxy)
        ids_by_f[frame_id].append(track_id)
        cls_by_f[frame_id].append(cls_idx)
        scores_by_f[frame_id].append(score)

    all_frame_ids = sorted(set(boxes_by_f) | set(ignored_by_f))
    frames: dict[int, MotFrameData] = {}
    for fid in all_frame_ids:
        b = boxes_by_f.get(fid, [])
        ig = ignored_by_f.get(fid, [])
        frames[fid] = MotFrameData(
            frame_id=fid,
            boxes_xyxy=np.asarray(b, dtype=np.float64).reshape(-1, 4),
            track_ids=np.asarray(ids_by_f.get(fid, []), dtype=np.int64),
            class_ids=np.asarray(cls_by_f.get(fid, []), dtype=np.int64),
            scores=np.asarray(scores_by_f.get(fid, []), dtype=np.float64),
            ignored_xyxy=np.asarray(ig, dtype=np.float64).reshape(-1, 4),
        )

    return MotSequenceData(name=path.stem, frames=frames)


def _filter_frame(
    frame: MotFrameData | None,
    class_ids: set[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame is None or len(frame.boxes_xyxy) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float64),
        )
    if class_ids is None:
        return frame.boxes_xyxy, frame.track_ids, frame.ignored_xyxy
    mask = np.isin(frame.class_ids, list(class_ids))
    return frame.boxes_xyxy[mask], frame.track_ids[mask], frame.ignored_xyxy


def _filter_ignored_preds(
    pred_boxes: np.ndarray,
    unmatched_pred_indices: np.ndarray,
    ignored_boxes: np.ndarray,
    use_ignored_regions: bool,
    ignore_ioa_thresh: float,
) -> np.ndarray:
    """Drop unmatched false positives overlapping VisDrone ignored regions."""
    if len(unmatched_pred_indices) == 0 or not use_ignored_regions or len(ignored_boxes) == 0:
        return unmatched_pred_indices
    sub_boxes = pred_boxes[unmatched_pred_indices]
    max_ioa = compute_ioa_matrix(sub_boxes, ignored_boxes).max(axis=1)
    keep = max_ioa < ignore_ioa_thresh
    return unmatched_pred_indices[keep]


def _match_frame_pairs(
    iou_mat: np.ndarray,
    iou_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match frame boxes by ``1 - IoU`` with ``IoU >= iou_thresh`` gating."""
    n_g, n_p = iou_mat.shape
    if n_g == 0 or n_p == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
            np.arange(n_g, dtype=np.int64),
            np.arange(n_p, dtype=np.int64),
        )

    row_idx, col_idx = linear_sum_assignment_np(1.0 - iou_mat, max_cost=1.0 - iou_thresh)
    matched_ious = iou_mat[row_idx, col_idx] if len(row_idx) > 0 else np.zeros((0,))

    matched_g_mask = np.zeros(n_g, dtype=bool)
    matched_p_mask = np.zeros(n_p, dtype=bool)
    matched_g_mask[row_idx] = True
    matched_p_mask[col_idx] = True
    return (
        row_idx,
        col_idx,
        matched_ious,
        np.where(~matched_g_mask)[0],
        np.where(~matched_p_mask)[0],
    )


def _evaluate_sequence_raw(
    gt_seq: MotSequenceData,
    pred_seq: MotSequenceData,
    class_ids: set[int] | None,
    iou_thresh: float,
    use_ignored_regions: bool,
    ignore_ioa_thresh: float,
) -> dict[str, Any]:
    """Compute raw sufficient statistics for CLEAR, IDF1, and HOTA on one sequence."""
    all_frames = sorted(set(gt_seq.frames) | set(pred_seq.frames))

    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    frag = 0
    iou_sum = 0.0

    last_pred_for_gt: dict[int, int] = {}
    prev_frame_matched_gt: dict[int, bool] = {}
    gt_total_frames: dict[int, int] = defaultdict(int)
    gt_matched_frames: dict[int, int] = defaultdict(int)
    valid_pred_frames: dict[int, int] = defaultdict(int)
    pair_overlap: dict[tuple[int, int], int] = defaultdict(int)

    # HOTA structures indexed by alpha step i in 0..18.
    n_alphas = len(HOTA_ALPHA_THRESHOLDS)
    hota_tp = np.zeros(n_alphas, dtype=np.int64)
    hota_fp = np.zeros(n_alphas, dtype=np.int64)
    hota_fn = np.zeros(n_alphas, dtype=np.int64)
    hota_gt_len: list[dict[int, int]] = [defaultdict(int) for _ in range(n_alphas)]
    hota_pred_len: list[dict[int, int]] = [defaultdict(int) for _ in range(n_alphas)]
    hota_tpa: list[dict[tuple[int, int], int]] = [defaultdict(int) for _ in range(n_alphas)]
    hota_tp_pairs: list[list[tuple[int, int]]] = [[] for _ in range(n_alphas)]

    for fid in all_frames:
        gt_boxes, gt_ids, ignored_boxes = _filter_frame(gt_seq.frames.get(fid), class_ids)
        pred_boxes, pred_ids, _ = _filter_frame(pred_seq.frames.get(fid), class_ids)

        for gid in gt_ids:
            gt_total_frames[int(gid)] += 1

        iou_full = compute_iou_matrix(gt_boxes, pred_boxes)

        # CLEAR MOT + IDF1 matching at primary iou_thresh.
        m_g, m_p, m_iou, un_g, un_p = _match_frame_pairs(iou_full, iou_thresh)
        valid_unmatched_p = _filter_ignored_preds(
            pred_boxes, un_p, ignored_boxes, use_ignored_regions, ignore_ioa_thresh
        )

        tp += len(m_g)
        fn += len(un_g)
        fp += len(valid_unmatched_p)
        iou_sum += float(m_iou.sum())

        matched_g_set: set[int] = set()
        for gi, pi in zip(m_g, m_p, strict=True):
            gid = int(gt_ids[gi])
            pid = int(pred_ids[pi])
            matched_g_set.add(gid)
            gt_matched_frames[gid] += 1
            valid_pred_frames[pid] += 1
            pair_overlap[(gid, pid)] += 1

            prev_pid = last_pred_for_gt.get(gid)
            if prev_pid is not None and prev_pid != pid:
                idsw += 1
            if prev_pid is not None and not prev_frame_matched_gt.get(gid, False):
                frag += 1
            last_pred_for_gt[gid] = pid
            prev_frame_matched_gt[gid] = True

        for ui in un_g:
            prev_frame_matched_gt[int(gt_ids[ui])] = False

        for upi in valid_unmatched_p:
            valid_pred_frames[int(pred_ids[upi])] += 1

        # HOTA matching across alpha in [0.05, ..., 0.95].
        for a_idx, alpha in enumerate(HOTA_ALPHA_THRESHOLDS):
            for gid in gt_ids:
                hota_gt_len[a_idx][int(gid)] += 1

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                ag, ap = linear_sum_assignment_np(1.0 - iou_full, max_cost=1.0 - float(alpha))
                matched_p_mask = np.zeros(len(pred_boxes), dtype=bool)
                matched_p_mask[ap] = True
                a_un_p = np.where(~matched_p_mask)[0]
                a_un_g_count = len(gt_boxes) - len(ag)
            else:
                ag = np.zeros((0,), dtype=np.int64)
                ap = np.zeros((0,), dtype=np.int64)
                a_un_p = np.arange(len(pred_boxes), dtype=np.int64)
                a_un_g_count = len(gt_boxes)

            a_valid_un_p = _filter_ignored_preds(
                pred_boxes, a_un_p, ignored_boxes, use_ignored_regions, ignore_ioa_thresh
            )
            hota_tp[a_idx] += len(ag)
            hota_fn[a_idx] += a_un_g_count
            hota_fp[a_idx] += len(a_valid_un_p)

            for gi, pi in zip(ag, ap, strict=True):
                pair = (int(gt_ids[gi]), int(pred_ids[pi]))
                hota_pred_len[a_idx][pair[1]] += 1
                hota_tpa[a_idx][pair] += 1
                hota_tp_pairs[a_idx].append(pair)
            for upi in a_valid_un_p:
                hota_pred_len[a_idx][int(pred_ids[upi])] += 1

    # Optimal global ID matching for IDF1.
    gt_unique = sorted(gt_total_frames)
    pred_unique = sorted(valid_pred_frames)
    idtp = 0
    if gt_unique and pred_unique:
        gt_idx_map = {gid: i for i, gid in enumerate(gt_unique)}
        pred_idx_map = {pid: j for j, pid in enumerate(pred_unique)}
        id_cost = np.zeros((len(gt_unique), len(pred_unique)), dtype=np.float64)
        for (gid, pid), ov in pair_overlap.items():
            id_cost[gt_idx_map[gid], pred_idx_map[pid]] = -float(ov)
        r_idx, c_idx = linear_sum_assignment_np(id_cost, max_cost=-0.5)
        idtp = int(sum(-id_cost[r, c] for r, c in zip(r_idx, c_idx, strict=True)))

    total_gt_count = sum(gt_total_frames.values())
    total_pred_count = sum(valid_pred_frames.values())
    idfn = total_gt_count - idtp
    idfp = total_pred_count - idtp

    # HOTA AssIoU sum per alpha for sequence/dataset aggregation.
    hota_ass_sum = np.zeros(n_alphas, dtype=np.float64)
    for a_idx in range(n_alphas):
        if not hota_tp_pairs[a_idx]:
            continue
        ass_sum = 0.0
        for gid, pid in hota_tp_pairs[a_idx]:
            tpa_val = hota_tpa[a_idx][(gid, pid)]
            denom = hota_gt_len[a_idx][gid] + hota_pred_len[a_idx][pid] - tpa_val
            if denom > 0:
                ass_sum += tpa_val / denom
        hota_ass_sum[a_idx] = ass_sum

    mt, pt, ml = 0, 0, 0
    for gid, tot in gt_total_frames.items():
        if tot <= 0:
            continue
        frac = gt_matched_frames.get(gid, 0) / tot
        if frac >= 0.8:
            mt += 1
        elif frac < 0.2:
            ml += 1
        else:
            pt += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "idsw": idsw,
        "frag": frag,
        "iou_sum": iou_sum,
        "total_gt": total_gt_count,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "mt": mt,
        "pt": pt,
        "ml": ml,
        "num_gt_tracks": len(gt_unique),
        "num_pred_tracks": len(pred_unique),
        "num_frames": len(all_frames),
        "hota_tp": hota_tp,
        "hota_fp": hota_fp,
        "hota_fn": hota_fn,
        "hota_ass_sum": hota_ass_sum,
    }


def _finalize_mot_metrics(raw_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate raw sufficient statistics across sequences into final MOT metrics."""
    tp = sum(r["tp"] for r in raw_list)
    fp = sum(r["fp"] for r in raw_list)
    fn = sum(r["fn"] for r in raw_list)
    idsw = sum(r["idsw"] for r in raw_list)
    frag = sum(r["frag"] for r in raw_list)
    iou_sum = sum(r["iou_sum"] for r in raw_list)
    total_gt = sum(r["total_gt"] for r in raw_list)
    idtp = sum(r["idtp"] for r in raw_list)
    idfp = sum(r["idfp"] for r in raw_list)
    idfn = sum(r["idfn"] for r in raw_list)
    mt = sum(r["mt"] for r in raw_list)
    pt = sum(r["pt"] for r in raw_list)
    ml = sum(r["ml"] for r in raw_list)

    mota = 1.0 - (fp + fn + idsw) / total_gt if total_gt > 0 else 0.0
    motp = iou_sum / tp if tp > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    idf1_denom = 2 * idtp + idfp + idfn
    idf1 = (2.0 * idtp / idf1_denom) if idf1_denom > 0 else 0.0
    idp = idtp / (idtp + idfp) if (idtp + idfp) > 0 else 0.0
    idr = idtp / (idtp + idfn) if (idtp + idfn) > 0 else 0.0

    n_alphas = len(HOTA_ALPHA_THRESHOLDS)
    hota_tp = np.sum([r["hota_tp"] for r in raw_list], axis=0)
    hota_fp = np.sum([r["hota_fp"] for r in raw_list], axis=0)
    hota_fn = np.sum([r["hota_fn"] for r in raw_list], axis=0)
    hota_ass_sum = np.sum([r["hota_ass_sum"] for r in raw_list], axis=0)

    deta_arr = np.zeros(n_alphas, dtype=np.float64)
    assa_arr = np.zeros(n_alphas, dtype=np.float64)
    hota_arr = np.zeros(n_alphas, dtype=np.float64)
    for a in range(n_alphas):
        det_denom = int(hota_tp[a] + hota_fp[a] + hota_fn[a])
        deta = float(hota_tp[a] / det_denom) if det_denom > 0 else 0.0
        assa = float(hota_ass_sum[a] / hota_tp[a]) if hota_tp[a] > 0 else 0.0
        deta_arr[a] = deta
        assa_arr[a] = assa
        hota_arr[a] = float(np.sqrt(max(0.0, deta * assa)))

    return {
        "HOTA": round(float(hota_arr.mean()), 6),
        "DetA": round(float(deta_arr.mean()), 6),
        "AssA": round(float(assa_arr.mean()), 6),
        "MOTA": round(float(mota), 6),
        "MOTP": round(float(motp), 6),
        "IDF1": round(float(idf1), 6),
        "IDP": round(float(idp), 6),
        "IDR": round(float(idr), 6),
        "Precision": round(float(precision), 6),
        "Recall": round(float(recall), 6),
        "IDSW": int(idsw),
        "Frag": int(frag),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "IDTP": int(idtp),
        "IDFP": int(idfp),
        "IDFN": int(idfn),
        "MT": int(mt),
        "PT": int(pt),
        "ML": int(ml),
        "total_gt": int(total_gt),
        "num_gt_tracks": int(sum(r["num_gt_tracks"] for r in raw_list)),
        "num_pred_tracks": int(sum(r["num_pred_tracks"] for r in raw_list)),
    }


def _resolve_slice_class_ids(slice_name: str) -> set[int]:
    if slice_name not in MOT_SLICE_CLASSES:
        raise ValueError(
            f"Unknown MOT slice {slice_name!r}; expected one of {sorted(MOT_SLICE_CLASSES)}"
        )
    name_to_idx = {name: i for i, name in enumerate(VisDroneConverter.CLASS_NAMES)}
    return {name_to_idx[name] for name in MOT_SLICE_CLASSES[slice_name]}


def evaluate_mot_sequence(
    gt_seq: MotSequenceData,
    pred_seq: MotSequenceData,
    class_ids: set[int] | None = None,
    iou_thresh: float = 0.5,
    use_ignored_regions: bool = True,
    ignore_ioa_thresh: float = 0.5,
) -> dict[str, Any]:
    """Evaluate MOT metrics (HOTA, MOTA, IDF1, IDSW, Frag) for one sequence."""
    raw = _evaluate_sequence_raw(
        gt_seq=gt_seq,
        pred_seq=pred_seq,
        class_ids=class_ids,
        iou_thresh=iou_thresh,
        use_ignored_regions=use_ignored_regions,
        ignore_ioa_thresh=ignore_ioa_thresh,
    )
    metrics = _finalize_mot_metrics([raw])
    metrics["sequence"] = gt_seq.name
    metrics["num_frames"] = raw["num_frames"]
    return metrics


def evaluate_mot_dataset(
    gt_dir: Path,
    pred_dir: Path,
    slices: tuple[str, ...] = ("mot_5", "traffic_vehicles", "all_10"),
    iou_thresh: float = 0.5,
    use_ignored_regions: bool = True,
    ignore_ioa_thresh: float = 0.5,
) -> dict[str, Any]:
    """Evaluate all ``*.txt`` sequences in ``gt_dir`` against ``pred_dir`` across slices."""
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"MOT ground-truth annotations dir not found: {gt_dir}")
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"MOT predictions dir not found: {pred_dir}")

    gt_files = sorted(p for p in gt_dir.glob("*.txt") if p.is_file())
    if not gt_files:
        raise FileNotFoundError(f"No .txt GT sequences found under: {gt_dir}")

    loaded_pairs: list[tuple[MotSequenceData, MotSequenceData]] = []
    for gt_file in gt_files:
        pred_file = pred_dir / gt_file.name
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing tracker output for {gt_file.name}: {pred_file}")
        loaded_pairs.append(
            (
                load_visdrone_mot_file(gt_file, is_gt=True),
                load_visdrone_mot_file(pred_file, is_gt=False),
            )
        )

    slice_reports: dict[str, Any] = {}
    for slice_name in slices:
        cls_ids = _resolve_slice_class_ids(slice_name)
        raw_list: list[dict[str, Any]] = []
        per_seq: dict[str, dict[str, Any]] = {}
        for gt_seq, pred_seq in loaded_pairs:
            raw = _evaluate_sequence_raw(
                gt_seq=gt_seq,
                pred_seq=pred_seq,
                class_ids=cls_ids,
                iou_thresh=iou_thresh,
                use_ignored_regions=use_ignored_regions,
                ignore_ioa_thresh=ignore_ioa_thresh,
            )
            raw_list.append(raw)
            seq_metrics = _finalize_mot_metrics([raw])
            seq_metrics["num_frames"] = raw["num_frames"]
            per_seq[gt_seq.name] = seq_metrics

        overall = _finalize_mot_metrics(raw_list)
        overall["classes"] = list(MOT_SLICE_CLASSES[slice_name])
        overall["num_sequences"] = len(loaded_pairs)
        overall["per_sequence"] = per_seq
        slice_reports[slice_name] = overall

    return {
        "gt_dir": str(gt_dir),
        "pred_dir": str(pred_dir),
        "settings": {
            "iou_thresh": iou_thresh,
            "use_ignored_regions": use_ignored_regions,
            "ignore_ioa_thresh": ignore_ioa_thresh,
            "slices": list(slices),
        },
        "slices": slice_reports,
    }


def format_mot_ablation_markdown(
    no_cmc_report: dict[str, Any],
    with_cmc_report: dict[str, Any],
    slice_name: str = "mot_5",
) -> str:
    """Render a side-by-side WITHOUT CMC vs. WITH CMC ablation Markdown table."""
    a = no_cmc_report["slices"][slice_name]
    b = with_cmc_report["slices"][slice_name]
    lines = [
        f"### CMC Ablation (`{slice_name}`: {', '.join(a.get('classes', []))})",
        "",
        "| Variant | HOTA | MOTA | IDF1 | Precision | Recall | IDSW | Frag | DetA | AssA |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        (
            f"| **Without CMC** | {a['HOTA'] * 100:.2f}% | {a['MOTA'] * 100:.2f}% | "
            f"{a['IDF1'] * 100:.2f}% | {a['Precision'] * 100:.2f}% | {a['Recall'] * 100:.2f}% | "
            f"{a['IDSW']} | {a['Frag']} | {a['DetA'] * 100:.2f}% | {a['AssA'] * 100:.2f}% |"
        ),
        (
            f"| **With CMC** | {b['HOTA'] * 100:.2f}% | {b['MOTA'] * 100:.2f}% | "
            f"{b['IDF1'] * 100:.2f}% | {b['Precision'] * 100:.2f}% | {b['Recall'] * 100:.2f}% | "
            f"{b['IDSW']} | {b['Frag']} | {b['DetA'] * 100:.2f}% | {b['AssA'] * 100:.2f}% |"
        ),
        (
            f"| **Delta (With - Without)** | {(b['HOTA'] - a['HOTA']) * 100:+.2f} pts | "
            f"{(b['MOTA'] - a['MOTA']) * 100:+.2f} pts | "
            f"{(b['IDF1'] - a['IDF1']) * 100:+.2f} pts | "
            f"{(b['Precision'] - a['Precision']) * 100:+.2f} pts | "
            f"{(b['Recall'] - a['Recall']) * 100:+.2f} pts | "
            f"{b['IDSW'] - a['IDSW']:+d} | {b['Frag'] - a['Frag']:+d} | "
            f"{(b['DetA'] - a['DetA']) * 100:+.2f} pts | "
            f"{(b['AssA'] - a['AssA']) * 100:+.2f} pts |"
        ),
    ]
    return "\n".join(lines)
