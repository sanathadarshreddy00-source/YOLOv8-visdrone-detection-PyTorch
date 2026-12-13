"""Unit tests for pure-NumPy COCO metrics, size buckets, ignored masking, and confusion matrix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visdrone.evaluation.det_metrics import (
    ImageDetections,
    ImageGroundTruth,
    compute_ioa_matrix,
    compute_iou_matrix,
    evaluate_detections,
    load_yolo_ground_truth,
)

CLASS_NAMES = ["pedestrian", "people", "car"]


def _make_gt(
    image_id: str,
    boxes: list[list[float]],
    classes: list[int],
    ignored: list[list[float]] | None = None,
) -> ImageGroundTruth:
    return ImageGroundTruth(
        image_id=image_id,
        width=1000,
        height=1000,
        boxes_xyxy=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        class_ids=np.asarray(classes, dtype=np.int64).reshape(-1),
        ignored_xyxy=np.asarray(ignored or [], dtype=np.float64).reshape(-1, 4),
    )


def _make_det(
    image_id: str,
    boxes: list[list[float]],
    scores: list[float],
    classes: list[int],
) -> ImageDetections:
    return ImageDetections(
        image_id=image_id,
        boxes_xyxy=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float64).reshape(-1),
        class_ids=np.asarray(classes, dtype=np.int64).reshape(-1),
    )


def test_iou_and_ioa_geometry() -> None:
    box_a = np.array([[0.0, 0.0, 10.0, 10.0]])
    box_b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    ious = compute_iou_matrix(box_a, box_b)
    assert ious.shape == (1, 3)
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[0, 1] == pytest.approx(50.0 / 150.0)
    assert ious[0, 2] == pytest.approx(0.0)

    small_pred = np.array([[10.0, 10.0, 20.0, 20.0]])
    big_ignored = np.array([[0.0, 0.0, 100.0, 100.0]])
    ioa = compute_ioa_matrix(small_pred, big_ignored)
    assert ioa[0, 0] == pytest.approx(1.0)


def test_perfect_predictions_score_one() -> None:
    gt = {"img1": _make_gt("img1", [[10, 10, 30, 30], [100, 100, 220, 220]], [0, 2])}
    det = {"img1": _make_det("img1", [[10, 10, 30, 30], [100, 100, 220, 220]], [0.95, 0.9], [0, 2])}

    res = evaluate_detections(gt, det, class_names=CLASS_NAMES)
    assert res["overall"]["mAP50"] == pytest.approx(1.0)
    assert res["overall"]["mAP50_95"] == pytest.approx(1.0)
    assert res["overall"]["recall50"] == pytest.approx(1.0)


def test_missed_and_false_positive_score_zero() -> None:
    gt = {"img1": _make_gt("img1", [[10, 10, 50, 50]], [2])}
    det = {"img1": _make_det("img1", [[300, 300, 340, 340]], [0.9], [2])}

    res = evaluate_detections(gt, det, class_names=CLASS_NAMES)
    assert res["overall"]["mAP50"] == pytest.approx(0.0)
    assert res["overall"]["mAP50_95"] == pytest.approx(0.0)
    assert res["overall"]["recall50"] == pytest.approx(0.0)


def test_multi_iou_threshold_decay() -> None:
    # GT is [0, 0, 100, 100] (area=10000). Pred [0, 0, 80, 100] has IoU=0.80.
    # Matches thresholds 0.50..0.80 (7/10 thresholds) and misses 0.85, 0.90, 0.95.
    gt = {"img1": _make_gt("img1", [[0, 0, 100, 100]], [2])}
    det = {"img1": _make_det("img1", [[0, 0, 80, 100]], [0.9], [2])}

    res = evaluate_detections(gt, det, class_names=CLASS_NAMES)
    assert res["overall"]["mAP50"] == pytest.approx(1.0)
    assert res["overall"]["mAP50_95"] == pytest.approx(0.7)


def test_coco_size_buckets_isolate_small_medium_large() -> None:
    # Small GT: 20x20=400 (<1024); Medium GT: 50x50=2500; Large GT: 120x120=14400
    gt = {
        "img1": _make_gt(
            "img1",
            [[10, 10, 30, 30], [100, 100, 150, 150], [300, 300, 420, 420]],
            [0, 2, 2],
        )
    }
    # Small is detected perfectly; Large has a huge FP + missed GT; Small AP_S stays 1.0.
    det = {
        "img1": _make_det(
            "img1",
            [[10, 10, 30, 30], [100, 100, 150, 150], [600, 600, 750, 750]],
            [0.95, 0.9, 0.85],
            [0, 2, 2],
        )
    }

    res = evaluate_detections(gt, det, class_names=CLASS_NAMES)
    assert res["overall"]["AP_S"] == pytest.approx(1.0)
    assert res["overall"]["AP_M"] == pytest.approx(1.0)
    assert res["overall"]["AP_L"] == pytest.approx(0.0)
    assert res["overall"]["gt_by_size"] == {"small": 1, "medium": 1, "large": 1}


def test_ignored_region_masking_suppresses_fp() -> None:
    gt = {
        "img1": _make_gt(
            "img1",
            [[10, 10, 50, 50]],
            [2],
            ignored=[[200, 200, 300, 300]],
        )
    }
    # Second prediction sits completely inside ignored region with higher score than true match.
    det = {
        "img1": _make_det(
            "img1",
            [[210, 210, 250, 250], [10, 10, 50, 50]],
            [0.99, 0.50],
            [2, 2],
        )
    }

    masked = evaluate_detections(gt, det, class_names=CLASS_NAMES, use_ignored_regions=True)
    unmasked = evaluate_detections(gt, det, class_names=CLASS_NAMES, use_ignored_regions=False)

    assert masked["overall"]["mAP50"] == pytest.approx(1.0)
    assert unmasked["overall"]["mAP50"] == pytest.approx(0.5, abs=0.02)


def test_confusion_matrix_tracks_class_swaps_and_background() -> None:
    gt = {"img1": _make_gt("img1", [[10, 10, 40, 40], [100, 100, 140, 140]], [0, 2])}
    # GT pedestrian (0) predicted as people (1); GT car (2) missed; extra FP car on background.
    det = {
        "img1": _make_det(
            "img1",
            [[10, 10, 40, 40], [300, 300, 340, 340]],
            [0.8, 0.6],
            [1, 2],
        )
    }

    res = evaluate_detections(gt, det, class_names=CLASS_NAMES, cm_conf=0.25, cm_iou=0.5)
    cm = res["confusion_matrix"]
    mat = np.asarray(cm["matrix"])
    assert mat[0, 1] == 1  # pedestrian -> people
    assert mat[2, 3] == 1  # car -> background (missed)
    assert mat[3, 2] == 1  # background -> car (FP)
    assert cm["top_class_confusions"] == [{"gt": "pedestrian", "pred": "people", "count": 1}]


def test_load_yolo_ground_truth_roundtrip(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    ign_dir = ds_dir / "ignored_regions"
    (ds_dir / "images" / "val").mkdir(parents=True)
    (ds_dir / "labels" / "val").mkdir(parents=True)
    ign_dir.mkdir(parents=True)

    Image.new("RGB", (200, 100)).save(ds_dir / "images" / "val" / "seq1_0001.jpg")
    # Center (100, 50), size (40, 20) -> xyxy [80, 40, 120, 60]
    (ds_dir / "labels" / "val" / "seq1_0001.txt").write_text(
        "3 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (ign_dir / "val.json").write_text(
        json.dumps({"split": "val", "regions": {"seq1_0001": [[10, 10, 20, 30]]}}),
        encoding="utf-8",
    )

    loaded = load_yolo_ground_truth(ds_dir, ign_dir, "val")
    assert list(loaded.keys()) == ["seq1_0001"]
    gt = loaded["seq1_0001"]
    assert (gt.width, gt.height) == (200, 100)
    assert gt.class_ids.tolist() == [3]
    assert np.allclose(gt.boxes_xyxy, [[80.0, 40.0, 120.0, 60.0]])
    assert np.allclose(gt.ignored_xyxy, [[10.0, 10.0, 30.0, 40.0]])


def test_traffic_subsets_and_operating_points() -> None:
    # Two matched traffic classes (car=3, van=4) plus missed pedestrian (0).
    gt = {
        "img1": _make_gt(
            "img1",
            [[10, 10, 50, 50], [80, 80, 120, 120], [150, 150, 180, 190]],
            [3, 4, 0],
            ignored=[[300, 300, 360, 360]],
        )
    }
    # Car TP (0.90), Van TP (0.85), low-conf FP car (0.12), FP inside ignored region (0.40).
    det = {
        "img1": _make_det(
            "img1",
            [[10, 10, 50, 50], [80, 80, 120, 120], [210, 210, 240, 240], [310, 310, 350, 350]],
            [0.90, 0.85, 0.12, 0.40],
            [3, 4, 3, 3],
        )
    }

    res = evaluate_detections(gt, det, use_ignored_regions=True)
    traffic = res["subsets"]["traffic_vehicles"]
    mot5 = res["subsets"]["mot_5"]

    assert traffic["mAP50"] == pytest.approx(1.0)
    assert mot5["mAP50"] == pytest.approx(2.0 / 3.0, abs=0.02)
    assert traffic["total_gt"] == 2
    assert mot5["total_gt"] == 3

    op_low = res["operating_points"]["0.10"]
    op_mid = res["operating_points"]["0.25"]
    assert op_low["tp"] == 2
    assert op_low["fp"] == 1
    assert op_low["fn"] == 1
    assert op_mid["tp"] == 2
    assert op_mid["fp"] == 0
    assert op_mid["fn"] == 1
    assert op_mid["traffic_vehicles"]["precision"] == pytest.approx(1.0)
    assert op_mid["traffic_vehicles"]["recall"] == pytest.approx(1.0)
    assert op_mid["traffic_vehicles"]["f1"] == pytest.approx(1.0)
