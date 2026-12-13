"""Deterministic CPU unit tests for tiled inference, WBF/NMS fusion, and run comparison."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from visdrone.evaluation import (
    discover_eval_reports,
    extract_run_row,
    format_comparison_markdown,
    load_eval_report,
    sort_run_rows,
)
from visdrone.inference import (
    TileBox,
    TilingConfig,
    collect_tiled_predictions,
    compute_tile_grid,
    fuse_detections_nms,
    fuse_detections_wbf,
    fuse_tile_detections,
    remap_tile_boxes,
    tiling_config_from_dict,
)


class _DummyTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def detach(self) -> _DummyTensor:
        return self

    def cpu(self) -> _DummyTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _DummyBoxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[int]) -> None:
        self.xyxy = _DummyTensor(np.asarray(xyxy, dtype=np.float32).reshape(-1, 4))
        self.conf = _DummyTensor(np.asarray(conf, dtype=np.float32).reshape(-1))
        self.cls = _DummyTensor(np.asarray(cls, dtype=np.int64).reshape(-1))

    def __len__(self) -> int:
        return len(self.conf._arr)


class _DummyTiledModel:
    """Emit a deterministic object detection in crop coordinates matching input size."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, source: Any, imgsz: int, **kwargs: Any) -> list[Any]:
        sources = source if isinstance(source, list) else [source]
        self.calls.append({"num_sources": len(sources), "imgsz": imgsz})
        outputs = []
        for im in sources:
            w, _h = im.size
            if w == 640:
                # Local small vehicle box near top-left of each 640px crop.
                boxes = _DummyBoxes([[10.0, 20.0, 40.0, 50.0]], [0.9], [3])
            else:
                # Large bus detected only on the full-frame pass.
                boxes = _DummyBoxes([[100.0, 100.0, 450.0, 320.0]], [0.85], [8])
            outputs.append(SimpleNamespace(boxes=boxes))
        return outputs


def test_compute_tile_grid_covers_full_frame_and_clamps_edges() -> None:
    tiles = compute_tile_grid(1360, 765, slice_size=640, overlap_ratio=0.2, include_full_frame=True)
    crop_tiles = [t for t in tiles if not t.is_full_frame]
    full_tiles = [t for t in tiles if t.is_full_frame]

    assert len(full_tiles) == 1
    assert full_tiles[0] == TileBox(0, 0, 1360, 765, is_full_frame=True)
    # Stride = round(640 * 0.8) = 512 -> xs: [0, 512, 720], ys: [0, 125]
    assert len(crop_tiles) == 6
    for tile in crop_tiles:
        assert tile.x1 - tile.x0 == 640
        assert tile.y1 - tile.y0 == 640
        assert 0 <= tile.x0 < tile.x1 <= 1360
        assert 0 <= tile.y0 < tile.y1 <= 765

    # Every pixel inside (1360, 765) is covered by at least one crop tile.
    covered = np.zeros((765, 1360), dtype=bool)
    for tile in crop_tiles:
        covered[tile.y0 : tile.y1, tile.x0 : tile.x1] = True
    assert bool(np.all(covered))


def test_compute_tile_grid_small_image_and_invalid_args() -> None:
    tiles = compute_tile_grid(400, 300, slice_size=640, overlap_ratio=0.2, include_full_frame=True)
    assert tiles == [TileBox(0, 0, 400, 300, is_full_frame=False)]

    with pytest.raises(ValueError, match="positive"):
        compute_tile_grid(0, 100)
    with pytest.raises(ValueError, match="overlap_ratio"):
        compute_tile_grid(1000, 1000, overlap_ratio=1.0)


def test_remap_tile_boxes_shifts_and_clamps() -> None:
    tile = TileBox(500, 100, 1140, 740)
    local = np.array([[10.0, 20.0, 50.0, 80.0], [900.0, 700.0, 950.0, 750.0]])
    shifted = remap_tile_boxes(local, tile, img_width=1360, img_height=765)
    assert np.allclose(shifted[0], [510.0, 120.0, 550.0, 180.0])
    assert np.allclose(shifted[1], [1360.0, 765.0, 1360.0, 765.0])

    empty = remap_tile_boxes(np.zeros((0, 4)), tile, img_width=1360, img_height=765)
    assert empty.shape == (0, 4)


def test_fuse_detections_wbf_weighted_coords_and_unattenuated_single_tile() -> None:
    # Overlapping same-class detections + isolated single-tile detection + different-class overlap.
    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [110.0, 100.0, 210.0, 200.0],
            [500.0, 500.0, 540.0, 540.0],
            [100.0, 100.0, 200.0, 200.0],
        ]
    )
    scores = np.array([0.8, 0.4, 0.7, 0.9])
    classes = np.array([3, 3, 3, 4])

    f_boxes, f_scores, f_cls = fuse_detections_wbf(
        boxes, scores, classes, iou_thresh=0.55, skip_box_thr=0.05
    )

    assert len(f_scores) == 3
    # Class 4 (0.9) ranks first; merged class 3 has mean score (0.8 + 0.4) / 2 = 0.6;
    # single-tile class 3 keeps unattenuated 0.7.
    assert f_cls.tolist() == [4, 3, 3]
    assert np.allclose(f_scores, [0.9, 0.7, 0.6])
    # Weighted x1 = (0.8 * 100 + 0.4 * 110) / (0.8 + 0.4) = 103.3333
    assert np.allclose(f_boxes[2], [100.0 + 10.0 / 3.0, 100.0, 200.0 + 10.0 / 3.0, 200.0])


def test_fuse_detections_nms_and_ios_containment() -> None:
    boxes = np.array(
        [
            [100.0, 100.0, 300.0, 300.0],  # full bus
            [100.0, 100.0, 140.0, 300.0],  # seam-clipped fragment of bus
        ]
    )
    scores = np.array([0.85, 0.55])
    classes = np.array([8, 8])

    # NMS keeps only the top overlapping box only if IoU >= iou_thresh (here IoU is low ~0.2).
    nms_boxes, _, _ = fuse_detections_nms(boxes, scores, classes, iou_thresh=0.55)
    assert len(nms_boxes) == 2

    # WBF with ios_thresh=0.8 suppresses the smaller fragment inside the full bus box.
    det = fuse_tile_detections(
        "img1", boxes, scores, classes, mode="wbf", iou_thresh=0.55, ios_thresh=0.8
    )
    assert len(det.scores) == 1
    assert np.allclose(det.boxes_xyxy[0], [100.0, 100.0, 300.0, 300.0])


def test_collect_tiled_predictions_end_to_end(tmp_path: Path) -> None:
    img_path = tmp_path / "seq01_0001.jpg"
    Image.new("RGB", (1000, 700)).save(img_path)

    cfg = tiling_config_from_dict(
        {
            "enabled": True,
            "slice_size": 640,
            "overlap_ratio": 0.2,
            "fusion": "wbf",
            "include_full_frame": True,
            "tile_batch_size": 2,
        }
    )
    assert isinstance(cfg, TilingConfig)

    model = _DummyTiledModel()
    dets, stats = collect_tiled_predictions(
        model=model,
        image_paths=[img_path],
        tiling_cfg=cfg,
        imgsz=1280,
        conf=0.25,
        iou=0.7,
        max_det=100,
        warmup_images=0,
    )

    assert "seq01_0001" in dets
    det = dets["seq01_0001"]
    # 4 crop tiles (2x2 for 1000x700 @ 640) + 1 full frame = 5 passes total.
    assert stats["avg_tiles_per_image"] == pytest.approx(5.0)
    assert any(cls_id == 8 for cls_id in det.class_ids.tolist())
    assert any(cls_id == 3 for cls_id in det.class_ids.tolist())
    # Batched crop calls used imgsz=640, full-frame call used imgsz=1280.
    assert any(call["imgsz"] == 640 and call["num_sources"] == 2 for call in model.calls)
    assert any(call["imgsz"] == 1280 and call["num_sources"] == 1 for call in model.calls)


def test_compare_reports_supports_legacy_and_v2_schemas(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    r_v1 = eval_dir / "v1_baseline_val"
    r_v2 = eval_dir / "r2_yolo26s_val_tiled"
    r_v1.mkdir(parents=True)
    r_v2.mkdir(parents=True)

    # Legacy Step 2.1 schema (no subsets, operating_points, or tiling).
    (r_v1 / "metrics.json").write_text(
        json.dumps(
            {
                "split": "val",
                "config": {"imgsz": 640},
                "latency": {"mean_ms": 28.45, "p95_ms": 39.0, "fps": 35.15},
                "metrics": {"overall": {"mAP50": 0.2348, "mAP50_95": 0.1309, "AP_S": 0.0676}},
            }
        ),
        encoding="utf-8",
    )
    # Full Step 2.3 schema.
    (r_v2 / "metrics.json").write_text(
        json.dumps(
            {
                "split": "val",
                "config": {
                    "imgsz": 1280,
                    "tiling": {"enabled": True, "fusion": "wbf", "slice_size": 640},
                },
                "latency": {"mean_ms": 140.0, "p95_ms": 160.0, "fps": 7.14},
                "metrics": {
                    "overall": {"mAP50": 0.48, "mAP50_95": 0.29, "AP_S": 0.19},
                    "subsets": {
                        "traffic_vehicles": {"mAP50": 0.62},
                        "mot_5": {"mAP50": 0.58},
                    },
                    "operating_points": {"0.25": {"f1": 0.55}},
                },
            }
        ),
        encoding="utf-8",
    )

    found = discover_eval_reports(eval_dir)
    assert len(found) == 2

    rows = [extract_run_row(load_eval_report(p)) for p in found]
    sorted_rows = sort_run_rows(rows, sort_by="mAP50")
    assert sorted_rows[0]["label"] == "r2_yolo26s_val_tiled"
    assert sorted_rows[0]["mode"] == "tiled-wbf@640"
    assert sorted_rows[1]["mode"] == "native"

    md = format_comparison_markdown(sorted_rows)
    assert "| r2_yolo26s_val_tiled | val | tiled-wbf@640 | 1280 | 48.00% |" in md
    assert "| v1_baseline_val | val | native | 640 | 23.48% | 13.09% | 6.76% | n/a |" in md
