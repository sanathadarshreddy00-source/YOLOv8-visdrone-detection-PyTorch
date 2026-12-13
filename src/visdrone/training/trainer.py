"""Config-faithful Ultralytics YOLO training runner."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from visdrone.utils import paths
from visdrone.utils.logging import save_experiment_config
from visdrone.utils.reproducibility import set_seed

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def load_train_config(config_path: Path | str) -> dict[str, Any]:
    """Load a training YAML configuration relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Training config not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate_optimizer_config(optimizer_cfg: dict[str, Any]) -> None:
    """Reject silent ``optimizer='auto'`` fallback unless explicitly allowed."""
    opt_name = str(optimizer_cfg.get("name", ""))
    allow_auto = bool(optimizer_cfg.get("allow_auto", False))
    if opt_name.lower() == "auto" and not allow_auto:
        raise ValueError(
            "optimizer.name='auto' silently overrides lr0/momentum in Ultralytics. "
            "Set an explicit optimizer (e.g. 'SGD' or 'AdamW') or set optimizer.allow_auto=true."
        )


def _resolve_unique_run_dir(
    project_dir: Path,
    name: str,
    *,
    exist_ok: bool,
) -> tuple[str, Path]:
    """Return a single directory shared by experiment metadata and Ultralytics outputs."""
    candidate_dir = project_dir / name
    if exist_ok or not candidate_dir.exists():
        return name, candidate_dir

    idx = 2
    while (project_dir / f"{name}_{idx}").exists():
        idx += 1
    unique_name = f"{name}_{idx}"
    return unique_name, project_dir / unique_name


def _read_split_hashes() -> dict[str, Any] | None:
    manifest_path = paths.SPLITS / "split_manifest.json"
    if not manifest_path.is_file():
        return None
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    return {
        "counts": manifest.get("counts"),
        "sha256": manifest.get("sha256"),
        "sequence_overlaps": manifest.get("sequence_overlaps"),
    }


def build_model(
    model_cfg: dict[str, Any],
    *,
    resume_path: str | Path | None = None,
    yolo_cls: type[Any] | None = None,
) -> Any:
    """Instantiate an Ultralytics ``YOLO`` model from config or checkpoint."""
    if yolo_cls is None:
        from ultralytics import YOLO

        yolo_cls = YOLO

    if resume_path is not None:
        resolved = paths.resolve_config_path(resume_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resolved}")
        return yolo_cls(str(resolved))

    cfg_ref = model_cfg.get("cfg")
    if cfg_ref:
        model = yolo_cls(str(cfg_ref))
        weights_ref = model_cfg.get("weights")
        if weights_ref:
            model.load(str(weights_ref))
        return model

    model_name = str(model_cfg.get("weights") or model_cfg["name"])
    pretrained = bool(model_cfg.get("pretrained", True))
    if model_name.endswith((".pt", ".yaml")):
        model_ref = model_name
    else:
        model_ref = f"{model_name}.pt" if pretrained else f"{model_name}.yaml"
    return yolo_cls(model_ref)


def train_detector(
    config_path: Path | str = "configs/train/baseline_640.yaml",
    overrides: dict[str, Any] | None = None,
    *,
    yolo_cls: type[Any] | None = None,
) -> Any:
    """Train a YOLO detector strictly according to YAML config + CLI overrides."""
    config = load_train_config(config_path)
    overrides = overrides or {}

    if overrides.get("model"):
        config["model"]["name"] = overrides["model"]
    if overrides.get("epochs") is not None:
        config["training"]["epochs"] = int(overrides["epochs"])
    if overrides.get("imgsz") is not None:
        config["training"]["imgsz"] = int(overrides["imgsz"])
    if overrides.get("batch") is not None:
        config["training"]["batch"] = int(overrides["batch"])
    if overrides.get("workers") is not None:
        config["data"]["workers"] = int(overrides["workers"])
    if overrides.get("device") is not None:
        config["training"]["device"] = overrides["device"]
    if overrides.get("project"):
        config["logging"]["project"] = str(overrides["project"])
    if overrides.get("save_period") is not None:
        config["training"]["save_period"] = int(overrides["save_period"])

    validate_optimizer_config(config.get("optimizer", {}))

    set_seed(int(config["seed"]))

    resume_override = overrides.get("resume") or config["training"].get("resume")
    if resume_override:
        model = build_model(config["model"], resume_path=resume_override, yolo_cls=yolo_cls)
        return model.train(resume=True)

    template_yaml = paths.resolve_config_path(config["data"]["yaml_path"])
    runtime_data_yaml = paths.write_ultralytics_data_yaml(template_path=template_yaml)

    model = build_model(config["model"], yolo_cls=yolo_cls)

    model_name = str(config["model"]["name"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(model_name).stem if model_name.endswith((".pt", ".yaml")) else model_name
    requested_name = str(overrides["name"]) if overrides.get("name") else f"{stem}_{timestamp}"

    project_dir = paths.resolve_config_path(config["logging"]["project"])
    experiment_name, run_dir = _resolve_unique_run_dir(
        project_dir,
        requested_name,
        exist_ok=bool(config["logging"]["exist_ok"]),
    )
    paths.ensure_dirs(run_dir, paths.LOGS)

    metadata = {
        "config_path": str(paths.resolve_config_path(config_path)),
        "runtime_data_yaml": str(runtime_data_yaml),
        "split_manifest": _read_split_hashes(),
    }
    save_experiment_config(config, run_dir, metadata=metadata)

    opt_cfg = config["optimizer"]
    aug_cfg = config["augmentation"]
    loss_cfg = config["loss"]
    inf_cfg = config["inference"]
    log_cfg = config["logging"]
    trn_cfg = config["training"]
    data_cfg = config["data"]

    results = model.train(
        data=str(runtime_data_yaml),
        epochs=int(trn_cfg["epochs"]),
        imgsz=int(trn_cfg["imgsz"]),
        batch=int(trn_cfg["batch"]),
        device=trn_cfg["device"],
        close_mosaic=int(trn_cfg.get("close_mosaic", 10)),
        multi_scale=float(trn_cfg.get("multi_scale", 0.0)),
        optimizer=opt_cfg["name"],
        lr0=float(opt_cfg["lr0"]),
        lrf=float(opt_cfg["lrf"]),
        cos_lr=bool(opt_cfg.get("cos_lr", False)),
        momentum=float(opt_cfg["momentum"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        warmup_epochs=float(opt_cfg["warmup_epochs"]),
        warmup_momentum=float(opt_cfg["warmup_momentum"]),
        warmup_bias_lr=float(opt_cfg["warmup_bias_lr"]),
        nbs=int(opt_cfg.get("nbs", 64)),
        hsv_h=float(aug_cfg["hsv_h"]),
        hsv_s=float(aug_cfg["hsv_s"]),
        hsv_v=float(aug_cfg["hsv_v"]),
        degrees=float(aug_cfg["degrees"]),
        translate=float(aug_cfg["translate"]),
        scale=float(aug_cfg["scale"]),
        shear=float(aug_cfg["shear"]),
        perspective=float(aug_cfg["perspective"]),
        flipud=float(aug_cfg["flipud"]),
        fliplr=float(aug_cfg["fliplr"]),
        mosaic=float(aug_cfg["mosaic"]),
        mixup=float(aug_cfg["mixup"]),
        copy_paste=float(aug_cfg["copy_paste"]),
        erasing=float(aug_cfg.get("erasing", 0.4)),
        box=float(loss_cfg["box"]),
        cls=float(loss_cfg["cls"]),
        dfl=float(loss_cfg["dfl"]),
        conf=float(inf_cfg["conf"]),
        iou=float(inf_cfg["iou"]),
        max_det=int(inf_cfg["max_det"]),
        project=str(project_dir),
        name=experiment_name,
        # trainer.py already guarantees unique naming above; pass exist_ok=True so Ultralytics
        # writes weights/results into run_dir alongside experiment_config.json.
        exist_ok=True,
        plots=bool(log_cfg["plots"]),
        save_json=bool(log_cfg["save_json"]),
        save=bool(trn_cfg["save"]),
        save_period=int(trn_cfg["save_period"]),
        amp=bool(trn_cfg["amp"]),
        patience=int(trn_cfg["patience"]),
        workers=int(data_cfg["workers"]),
        cache=data_cfg["cache"],
        verbose=bool(log_cfg["verbose"]),
        seed=int(config["seed"]),
        deterministic=bool(config["deterministic"]),
    )
    return results
