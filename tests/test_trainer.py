"""Unit tests for training config validation, model building, and Colab notebook hygiene."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from visdrone.training import (
    build_model,
    load_train_config,
    train_detector,
    validate_optimizer_config,
)
from visdrone.utils import paths


class _DummyYOLO:
    """Minimal Ultralytics YOLO stand-in for deterministic CPU unit tests."""

    def __init__(self, model_ref: str) -> None:
        self.model_ref = model_ref
        self.loaded_weights: list[str] = []
        self.train_calls: list[dict[str, Any]] = []

    def load(self, weights: str) -> _DummyYOLO:
        self.loaded_weights.append(weights)
        return self

    def train(self, **kwargs: Any) -> dict[str, Any]:
        self.train_calls.append(kwargs)
        return {"results_dict": {"metrics/mAP50(B)": 0.5}, "train_kwargs": kwargs}


def test_train_configs_load_and_validate() -> None:
    cfg_paths = [
        "configs/train/baseline_640.yaml",
        "configs/train/yolo11s_1280.yaml",
        "configs/train/yolo26s_1280.yaml",
    ]
    loaded = {p: load_train_config(p) for p in cfg_paths}

    for cfg in loaded.values():
        validate_optimizer_config(cfg["optimizer"])
        assert cfg["optimizer"]["name"] == "SGD"
        assert cfg["optimizer"]["nbs"] == 64
        assert cfg["logging"]["save_json"] is False

    assert loaded["configs/train/baseline_640.yaml"]["training"]["imgsz"] == 640
    assert loaded["configs/train/yolo11s_1280.yaml"]["training"]["imgsz"] == 1280
    assert loaded["configs/train/yolo26s_1280.yaml"]["training"]["imgsz"] == 1280


def test_r1_yolo11s_and_r2_yolo26s_controlled_parity() -> None:
    r1 = load_train_config("configs/train/yolo11s_1280.yaml")
    r2 = load_train_config("configs/train/yolo26s_1280.yaml")

    assert r1["model"]["name"] == "yolo11s"
    assert r2["model"]["name"] == "yolo26s"

    shared_sections = (
        "seed",
        "deterministic",
        "data",
        "training",
        "optimizer",
        "augmentation",
        "loss",
        "inference",
        "logging",
        "data_filtering",
        "split",
    )
    for section in shared_sections:
        assert r1[section] == r2[section], f"Controlled R1 vs R2 drift in section '{section}'"


def test_validate_optimizer_rejects_auto_unless_allowed() -> None:
    with pytest.raises(ValueError, match="allow_auto"):
        validate_optimizer_config({"name": "auto"})

    validate_optimizer_config({"name": "auto", "allow_auto": True})


def test_build_model_variants(tmp_path: Path) -> None:
    pretrained_model = build_model({"name": "yolo26s", "pretrained": True}, yolo_cls=_DummyYOLO)
    assert pretrained_model.model_ref == "yolo26s.pt"

    scratch_model = build_model({"name": "yolo26s", "pretrained": False}, yolo_cls=_DummyYOLO)
    assert scratch_model.model_ref == "yolo26s.yaml"

    arch_model = build_model(
        {"name": "yolo26s-p2", "cfg": "yolo26-p2.yaml", "weights": "yolo26s.pt"},
        yolo_cls=_DummyYOLO,
    )
    assert arch_model.model_ref == "yolo26-p2.yaml"
    assert arch_model.loaded_weights == ["yolo26s.pt"]

    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"stub")
    resumed_model = build_model({"name": "yolo26s"}, resume_path=ckpt, yolo_cls=_DummyYOLO)
    assert resumed_model.model_ref == str(ckpt)

    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        build_model({"name": "yolo26s"}, resume_path=tmp_path / "missing.pt", yolo_cls=_DummyYOLO)


def test_train_detector_forwards_hyperparams_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_data_yaml = tmp_path / "visdrone_runtime.yaml"
    fake_data_yaml.write_text("path: .\n", encoding="utf-8")

    monkeypatch.setattr(paths, "write_ultralytics_data_yaml", lambda template_path: fake_data_yaml)

    created_models: list[_DummyYOLO] = []

    class _CapturingYOLO(_DummyYOLO):
        def __init__(self, model_ref: str) -> None:
            super().__init__(model_ref)
            created_models.append(self)

    runs_dir = tmp_path / "runs"
    result = train_detector(
        config_path="configs/train/yolo26s_1280.yaml",
        overrides={
            "project": str(runs_dir),
            "name": "r2_unit_test",
            "batch": 4,
            "save_period": 5,
            "device": "cpu",
        },
        yolo_cls=_CapturingYOLO,
    )

    assert len(created_models) == 1
    assert created_models[0].model_ref == "yolo26s.pt"
    train_kwargs = result["train_kwargs"]
    assert train_kwargs["imgsz"] == 1280
    assert train_kwargs["batch"] == 4
    assert train_kwargs["nbs"] == 64
    assert train_kwargs["multi_scale"] == pytest.approx(0.0)
    assert train_kwargs["erasing"] == pytest.approx(0.4)
    assert train_kwargs["copy_paste"] == pytest.approx(0.25)
    assert train_kwargs["save_period"] == 5
    assert train_kwargs["save_json"] is False
    assert train_kwargs["project"] == str(runs_dir)
    assert train_kwargs["name"] == "r2_unit_test"
    assert train_kwargs["exist_ok"] is True
    assert (runs_dir / "r2_unit_test" / "experiment_config.json").is_file()

    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"stub")
    resume_result = train_detector(
        config_path="configs/train/yolo26s_1280.yaml",
        overrides={"resume": str(ckpt)},
        yolo_cls=_CapturingYOLO,
    )
    assert resume_result["train_kwargs"] == {"resume": True}


def test_train_detector_increments_existing_run_dir_without_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_data_yaml = tmp_path / "visdrone_runtime.yaml"
    fake_data_yaml.write_text("path: .\n", encoding="utf-8")
    monkeypatch.setattr(paths, "write_ultralytics_data_yaml", lambda template_path: fake_data_yaml)

    runs_dir = tmp_path / "runs"
    existing_dir = runs_dir / "r1_colab"
    existing_dir.mkdir(parents=True)
    sentinel = existing_dir / "keep.txt"
    sentinel.write_text("existing", encoding="utf-8")

    result = train_detector(
        config_path="configs/train/yolo11s_1280.yaml",
        overrides={"project": str(runs_dir), "name": "r1_colab", "device": "cpu"},
        yolo_cls=_DummyYOLO,
    )

    train_kwargs = result["train_kwargs"]
    assert train_kwargs["name"] == "r1_colab_2"
    assert train_kwargs["exist_ok"] is True
    assert (runs_dir / "r1_colab_2" / "experiment_config.json").is_file()
    assert sentinel.read_text(encoding="utf-8") == "existing"
    assert not (existing_dir / "experiment_config.json").exists()


def test_colab_notebook_valid_json_structure() -> None:
    nb_path = paths.PROJECT_ROOT / "notebooks" / "colab_train.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    all_sources = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    for expected in (
        "scripts/01_prepare_data.py",
        "scripts/02_train.py",
        "scripts/03_evaluate.py",
        "configs/train/yolo11s_1280.yaml",
        "configs/train/yolo26s_1280.yaml",
        "ASSETS_URL",
        "VisDrone2019-DET-train.zip",
    ):
        assert expected in all_sources
