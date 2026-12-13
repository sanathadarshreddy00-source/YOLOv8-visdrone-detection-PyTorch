"""Train a YOLO detector on VisDrone using a config-faithful YAML specification."""

from __future__ import annotations

import argparse

from visdrone.training import train_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO detector on VisDrone.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train/baseline_640.yaml",
        help="Training config YAML path (relative to project root).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override model name/path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--device", type=str, default=None, help="Override CUDA/CPU device.")
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Override logging output project directory (e.g. Google Drive path).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override experiment run directory name (default: <model>_<timestamp>).",
    )
    parser.add_argument(
        "--save-period",
        type=int,
        default=None,
        help="Override periodic checkpoint frequency in epochs.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from an existing last.pt checkpoint path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "save_period": args.save_period,
        "resume": args.resume,
    }
    results = train_detector(config_path=args.config, overrides=overrides)
    metrics = getattr(results, "results_dict", {}) or {}
    print("Training complete:")
    print(f"  mAP@0.5:      {metrics.get('metrics/mAP50(B)', 0.0):.4f}")
    print(f"  mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)', 0.0):.4f}")
    print(f"  Precision:    {metrics.get('metrics/precision(B)', 0.0):.4f}")
    print(f"  Recall:       {metrics.get('metrics/recall(B)', 0.0):.4f}")


if __name__ == "__main__":
    main()
