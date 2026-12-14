"""CPU-only unit tests for VisDrone MOT evaluation metrics (MOTA, IDF1, HOTA, CMC ablation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from visdrone.evaluation.mot_metrics import (
    MotFrameData,
    MotSequenceData,
    evaluate_mot_dataset,
    evaluate_mot_sequence,
    format_mot_ablation_markdown,
    linear_sum_assignment_np,
    load_visdrone_mot_file,
)


def _frame(
    frame_id: int,
    boxes: list[list[float]],
    ids: list[int],
    cls_ids: list[int],
    ignored: list[list[float]] | None = None,
) -> MotFrameData:
    return MotFrameData(
        frame_id=frame_id,
        boxes_xyxy=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        track_ids=np.asarray(ids, dtype=np.int64),
        class_ids=np.asarray(cls_ids, dtype=np.int64),
        scores=np.ones(len(ids), dtype=np.float64),
        ignored_xyxy=np.asarray(ignored or [], dtype=np.float64).reshape(-1, 4),
    )


def test_hungarian_assignment_rectangular_and_max_cost() -> None:
    cost = np.array([[0.9, 0.1], [0.8, 0.8], [0.2, 0.6]], dtype=np.float64)
    rows, cols = linear_sum_assignment_np(cost, max_cost=0.5)
    pairs = set(zip(rows.tolist(), cols.tolist(), strict=True))
    assert pairs == {(0, 1), (2, 0)}


def test_perfect_tracks_score_one() -> None:
    frames = {
        1: _frame(1, [[10, 10, 50, 50], [100, 100, 140, 140]], [1, 2], [3, 0]),
        2: _frame(2, [[20, 10, 60, 50], [110, 100, 150, 140]], [1, 2], [3, 0]),
        3: _frame(3, [[30, 10, 70, 50], [120, 100, 160, 140]], [1, 2], [3, 0]),
    }
    gt_seq = MotSequenceData(name="seq_perfect", frames=frames)
    pred_seq = MotSequenceData(name="seq_perfect", frames=frames)

    metrics = evaluate_mot_sequence(gt_seq, pred_seq)
    assert metrics["HOTA"] == pytest.approx(1.0)
    assert metrics["MOTA"] == pytest.approx(1.0)
    assert metrics["IDF1"] == pytest.approx(1.0)
    assert metrics["IDSW"] == 0
    assert metrics["Frag"] == 0
    assert metrics["MT"] == 2 and metrics["ML"] == 0


def test_mid_sequence_id_swap_reduces_mota_idf1_and_hota() -> None:
    gt_frames = {
        f: _frame(f, [[10.0 * f, 10.0, 10.0 * f + 30.0, 40.0]], [1], [3]) for f in range(1, 5)
    }
    pred_frames = {
        1: _frame(1, [[10.0, 10.0, 40.0, 40.0]], [1], [3]),
        2: _frame(2, [[20.0, 10.0, 50.0, 40.0]], [1], [3]),
        3: _frame(3, [[30.0, 10.0, 60.0, 40.0]], [2], [3]),
        4: _frame(4, [[40.0, 10.0, 70.0, 40.0]], [2], [3]),
    }
    metrics = evaluate_mot_sequence(
        MotSequenceData(name="swap", frames=gt_frames),
        MotSequenceData(name="swap", frames=pred_frames),
    )
    assert metrics["IDSW"] == 1
    assert metrics["MOTA"] == pytest.approx(0.75)
    assert metrics["IDF1"] == pytest.approx(0.5)
    assert metrics["HOTA"] == pytest.approx(np.sqrt(1.0 * 0.5), abs=1e-4)


def test_occlusion_gap_counts_fragmentation_without_id_switch() -> None:
    gt_frames = {f: _frame(f, [[10, 10, 40, 40]], [7], [3]) for f in range(1, 5)}
    pred_frames = {
        1: _frame(1, [[10, 10, 40, 40]], [1], [3]),
        2: _frame(2, [[10, 10, 40, 40]], [1], [3]),
        3: _frame(3, [], [], []),
        4: _frame(4, [[10, 10, 40, 40]], [1], [3]),
    }
    metrics = evaluate_mot_sequence(
        MotSequenceData(name="occ", frames=gt_frames),
        MotSequenceData(name="occ", frames=pred_frames),
    )
    assert metrics["IDSW"] == 0
    assert metrics["Frag"] == 1
    assert metrics["FN"] == 1
    assert metrics["MOTA"] == pytest.approx(0.75)


def test_ignored_region_masking_suppresses_fp() -> None:
    gt_frames = {
        1: _frame(1, [[10, 10, 40, 40]], [1], [3], ignored=[[200, 200, 260, 260]]),
    }
    pred_frames = {
        1: _frame(1, [[10, 10, 40, 40], [210, 210, 250, 250]], [1, 2], [3, 0]),
    }
    masked = evaluate_mot_sequence(
        MotSequenceData(name="ig", frames=gt_frames),
        MotSequenceData(name="ig", frames=pred_frames),
        use_ignored_regions=True,
    )
    unmasked = evaluate_mot_sequence(
        MotSequenceData(name="ig", frames=gt_frames),
        MotSequenceData(name="ig", frames=pred_frames),
        use_ignored_regions=False,
    )
    assert masked["FP"] == 0 and masked["MOTA"] == pytest.approx(1.0)
    assert unmasked["FP"] == 1 and unmasked["MOTA"] == pytest.approx(0.0)


def test_visdrone_mot_file_roundtrip_slices_and_cmc_ablation(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    no_cmc_dir = tmp_path / "no_cmc"
    with_cmc_dir = tmp_path / "with_cmc"
    gt_dir.mkdir()
    no_cmc_dir.mkdir()
    with_cmc_dir.mkdir()

    # Track 1: car (cat=4 -> idx 3), Track 2: motor (cat=10 -> idx 9), Ignored box (cat=0).
    (gt_dir / "seq01.txt").write_text(
        "\n".join(
            [
                "1,1,10,10,40,30,1,4,0,0",
                "1,2,100,100,20,20,1,10,0,0",
                "1,-1,300,300,50,50,0,0,0,0",
                "2,1,15,10,40,30,1,4,0,0",
                "2,2,105,100,20,20,1,10,0,0",
            ]
        ),
        encoding="utf-8",
    )
    (with_cmc_dir / "seq01.txt").write_text(
        "\n".join(
            [
                "1,11,10,10,40,30,0.9,4,-1,-1",
                "1,12,100,100,20,20,0.8,10,-1,-1",
                "1,99,305,305,40,40,0.7,4,-1,-1",  # inside ignored region -> suppressed
                "2,11,15,10,40,30,0.9,4,-1,-1",
                "2,12,105,100,20,20,0.8,10,-1,-1",
            ]
        ),
        encoding="utf-8",
    )
    (no_cmc_dir / "seq01.txt").write_text(
        "\n".join(
            [
                "1,11,10,10,40,30,0.9,4,-1,-1",
                "1,12,100,100,20,20,0.8,10,-1,-1",
                "2,21,15,10,40,30,0.9,4,-1,-1",  # ID switched under camera motion
                "2,12,105,100,20,20,0.8,10,-1,-1",
            ]
        ),
        encoding="utf-8",
    )

    gt_loaded = load_visdrone_mot_file(gt_dir / "seq01.txt", is_gt=True)
    assert len(gt_loaded.frames[1].boxes_xyxy) == 2
    assert len(gt_loaded.frames[1].ignored_xyxy) == 1

    with_cmc = evaluate_mot_dataset(gt_dir, with_cmc_dir)
    no_cmc = evaluate_mot_dataset(gt_dir, no_cmc_dir)

    # mot_5 excludes motor (cat=10), traffic_vehicles and all_10 include both tracks.
    assert with_cmc["slices"]["mot_5"]["total_gt"] == 2
    assert with_cmc["slices"]["traffic_vehicles"]["total_gt"] == 4
    assert with_cmc["slices"]["all_10"]["MOTA"] == pytest.approx(1.0)
    assert no_cmc["slices"]["mot_5"]["IDSW"] == 1

    md = format_mot_ablation_markdown(no_cmc, with_cmc, slice_name="mot_5")
    assert "Without CMC" in md and "With CMC" in md and "+50.00 pts" in md
