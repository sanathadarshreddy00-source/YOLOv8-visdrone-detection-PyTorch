"""Deterministic CPU unit tests for ONNX export, INT8 calibration sampling, and parity utils."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from visdrone.evaluation import evaluate_predictions_json, extract_run_row
from visdrone.inference import (
    decode_onnx_output,
    export_to_onnx,
    generate_calibration_list,
    infer_decoder_type,
    letterbox_image,
    load_trt_mot_config,
    preprocess_bgr_to_nchw,
)
from visdrone.inference import export as export_mod


def test_trt_mot_config_loads() -> None:
    cfg = load_trt_mot_config("configs/trt_mot.yaml")
    assert cfg["export"]["imgsz"] == 1280
    assert cfg["export"]["opset"] == 17
    assert cfg["export"]["dynamic"] is False
    assert cfg["calibration"]["split"] == "train"
    assert cfg["calibration"]["num_images"] == 300
    assert cfg["tensorrt"]["precisions"] == ["fp32", "fp16", "int8"]
    assert cfg["tracker"]["cmc_enabled"] is True


def test_generate_calibration_list_stratified_and_zero_leakage(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for seq in ("seqA", "seqB", "seqC"):
        for idx in range(4):
            (train_dir / f"{seq}_{idx:04d}.jpg").write_bytes(b"img")

    list_path = tmp_path / "splits" / "int8_calib_train.txt"
    manifest_path = tmp_path / "splits" / "int8_calib_manifest.json"
    manifest = generate_calibration_list(
        num_images=6,
        seed=42,
        train_images_dir=train_dir,
        list_path=list_path,
        manifest_path=manifest_path,
        forbidden_stems={"other_0001"},
    )

    assert manifest["num_images"] == 6
    assert manifest["unique_sequences"] == 3
    assert manifest["forbidden_overlap"] == 0
    lines = [ln for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 6
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved_manifest["sha256"] == manifest["sha256"]

    with pytest.raises(ValueError, match="Leakage detected"):
        generate_calibration_list(
            num_images=12,
            seed=42,
            train_images_dir=train_dir,
            list_path=list_path,
            manifest_path=manifest_path,
            forbidden_stems={"seqA_0000"},
        )


def test_letterbox_and_preprocess_geometry() -> None:
    # Wide VisDrone frame 1360x765 -> r = 1280/1360, new_h = 720, pad_y = 280
    img = np.zeros((765, 1360, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # pure red in BGR

    padded, ratio, (pad_x, pad_y) = letterbox_image(img, target_size=1280)
    assert padded.shape == (1280, 1280, 3)
    assert ratio == pytest.approx(1280.0 / 1360.0)
    assert pad_x == 0
    assert pad_y == 280
    # Top border should be pad_value=114.
    assert tuple(padded[0, 0]) == (114, 114, 114)

    tensor, _, _ = preprocess_bgr_to_nchw(img, target_size=1280)
    assert tensor.shape == (1, 3, 1280, 1280)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    # Red channel mapped to RGB channel 0 inside active image band (y=280..999).
    assert tensor[0, 0, 500, 500] == pytest.approx(1.0)
    assert tensor[0, 2, 500, 500] == pytest.approx(0.0)


def test_decode_onnx_end2end_and_raw_nms() -> None:
    assert infer_decoder_type([1, 300, 6]) == "yolo_end2end"
    assert infer_decoder_type([1, 14, 33600]) == "yolo_raw_nms"
    assert infer_decoder_type([1, 10]) == "unknown"

    ratio = 1280.0 / 1360.0
    pad = (0, 280)
    orig_hw = (765, 1360)

    # End2End (YOLO26): [x1, y1, x2, y2, score, cls] in padded 1280x1280 coordinates.
    e2e_raw = np.zeros((1, 4, 6), dtype=np.float32)
    e2e_raw[0, 0] = [100.0, 380.0, 200.0, 480.0, 0.92, 3.0]
    e2e_raw[0, 1] = [0.0, 0.0, 50.0, 50.0, 0.0001, 1.0]  # below conf_thresh
    boxes, scores, cls_ids = decode_onnx_output(
        e2e_raw, decoder_type="yolo_end2end", ratio=ratio, pad=pad, orig_hw=orig_hw, conf_thresh=0.1
    )
    assert len(scores) == 1
    assert cls_ids.tolist() == [3]
    assert np.allclose(
        boxes[0],
        [100.0 / ratio, (380.0 - 280.0) / ratio, 200.0 / ratio, (480.0 - 280.0) / ratio],
        atol=1e-4,
    )

    # Raw NMS (YOLO11): (1, 14, 3) with two overlapping class-3 detections + one low-score.
    raw = np.zeros((1, 14, 3), dtype=np.float32)
    raw[0, :4, 0] = [150.0, 430.0, 100.0, 100.0]
    raw[0, 4 + 3, 0] = 0.90
    raw[0, :4, 1] = [154.0, 432.0, 100.0, 100.0]
    raw[0, 4 + 3, 1] = 0.60
    raw[0, :4, 2] = [500.0, 500.0, 40.0, 40.0]
    raw[0, 4 + 0, 2] = 0.05

    n_boxes, n_scores, n_cls = decode_onnx_output(
        raw,
        decoder_type="yolo_raw_nms",
        ratio=ratio,
        pad=pad,
        orig_hw=orig_hw,
        conf_thresh=0.1,
        iou_thresh=0.5,
    )
    assert len(n_scores) == 1
    assert n_cls.tolist() == [3]
    assert n_scores[0] == pytest.approx(0.90)
    assert np.allclose(n_boxes[0], boxes[0], atol=1e-4)


def test_export_to_onnx_writes_sidecar_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "r2_run" / "weights" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pt-stub")

    exported_src = tmp_path / "r2_run" / "weights" / "best.onnx"
    export_calls: list[dict[str, Any]] = []

    class _DummyExportYOLO:
        def __init__(self, weights_ref: str) -> None:
            self.weights_ref = weights_ref

        def export(self, **kwargs: Any) -> str:
            export_calls.append(kwargs)
            exported_src.write_bytes(b"onnx-stub")
            return str(exported_src)

    monkeypatch.setattr(
        export_mod,
        "inspect_onnx_model",
        lambda path: {
            "onnx_path": str(path),
            "size_mb": 0.01,
            "sha256": "abc",
            "opset": 17,
            "inputs": [{"name": "images", "shape": [1, 3, 1280, 1280]}],
            "outputs": [{"name": "output0", "shape": [1, 300, 6]}],
            "decoder_type": "yolo_end2end",
        },
    )

    out_dir = tmp_path / "exports"
    sidecar = export_to_onnx(
        ckpt,
        output_dir=out_dir,
        imgsz=1280,
        opset=17,
        simplify=True,
        dynamic=False,
        nms=False,
        tag="r2_yolo26s",
        yolo_cls=_DummyExportYOLO,
    )

    assert export_calls == [
        {
            "format": "onnx",
            "imgsz": 1280,
            "opset": 17,
            "simplify": True,
            "dynamic": False,
            "batch": 1,
            "half": False,
            "nms": False,
        }
    ]
    onnx_target = out_dir / "r2_yolo26s_1280.onnx"
    sidecar_target = out_dir / "r2_yolo26s_1280.export.json"
    assert onnx_target.is_file()
    assert sidecar_target.is_file()
    assert sidecar["onnx"]["decoder_type"] == "yolo_end2end"

    row = extract_run_row(
        {
            "split": "val",
            "config": {
                "runtime": "onnxruntime",
                "provider": "CUDAExecutionProvider",
                "imgsz": 1280,
            },
            "latency": {"mean_ms": 20.0, "p95_ms": 24.0, "fps": 50.0},
            "metrics": {"overall": {"mAP50": 0.53, "mAP50_95": 0.33, "AP_S": 0.24}},
        },
        label="r2_onnx",
    )
    assert row["mode"] == "onnx-cuda"


def test_evaluate_predictions_json_and_trt_compare_mode(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    ign_dir = ds_dir / "ignored_regions"
    (ds_dir / "images" / "val").mkdir(parents=True)
    (ds_dir / "labels" / "val").mkdir(parents=True)
    ign_dir.mkdir(parents=True)

    Image.new("RGB", (200, 100)).save(ds_dir / "images" / "val" / "seq1_0001.jpg")
    # Class 3 (car), pixel xyxy [80, 40, 120, 60]
    (ds_dir / "labels" / "val" / "seq1_0001.txt").write_text(
        "3 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (ign_dir / "val.json").write_text(json.dumps({"split": "val", "regions": {}}), encoding="utf-8")

    pred_json = tmp_path / "trt_preds.json"
    pred_json.write_text(
        json.dumps(
            {
                "runtime": "tensorrt",
                "engine": "r2_yolo26s_e2e_1280_fp16.engine",
                "precision": "fp16",
                "decoder_type": "yolo_end2end",
                "imgsz": 1280,
                "conf": 0.001,
                "iou": 0.7,
                "max_det": 500,
                "latency": {"mean_ms": 10.5, "p95_ms": 12.0, "fps": 95.2, "gpu_name": "RTX 3060"},
                "detections": {
                    "seq1_0001": {
                        "boxes_xyxy": [[80.0, 40.0, 120.0, 60.0]],
                        "scores": [0.95],
                        "class_ids": [3],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_predictions_json(
        pred_json,
        split="val",
        tag="r2_e2e_fp16",
        dataset_dir=ds_dir,
        ignored_regions_dir=ign_dir,
        output_eval_dir=tmp_path / "eval",
    )
    assert report["metrics"]["overall"]["mAP50"] == pytest.approx(1.0)
    assert Path(report["report_path"]).is_file()

    row = extract_run_row(report, label="r2_trt_fp16")
    assert row["mode"] == "trt-fp16"
    assert row["fps"] == pytest.approx(95.2)
