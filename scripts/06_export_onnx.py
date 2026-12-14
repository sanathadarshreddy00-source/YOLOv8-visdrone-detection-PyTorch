"""Export YOLO checkpoints to static ONNX, build INT8 calib list, and run ONNX parity eval."""

from __future__ import annotations

import argparse

from visdrone.inference import (
    evaluate_onnx_model,
    export_to_onnx,
    generate_calibration_list,
    load_trt_mot_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO checkpoint to static ONNX and verify ONNX Runtime parity."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/trt_mot.yaml",
        help="TRT/MOT config YAML path (relative to project root).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to PyTorch .pt checkpoint to export to ONNX.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output filename prefix tag (default: checkpoint run folder name).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=None, help="Override export square image size."
    )
    parser.add_argument("--opset", type=int, default=None, help="Override ONNX opset version.")
    parser.add_argument(
        "--generate-calib",
        action="store_true",
        help="Generate stratified DET-train INT8 calibration image list and manifest.",
    )
    parser.add_argument(
        "--nms-free",
        action="store_true",
        help="Pass nms=False to preserve YOLO26 one2one NMS-free (1, K, 6) ONNX output.",
    )
    parser.add_argument(
        "--eval-val",
        action="store_true",
        help="Evaluate exported ONNX model on DET-val for PyTorch parity verification.",
    )
    parser.add_argument(
        "--provider",
        choices=["cuda", "cpu"],
        default="cuda",
        help="ONNX Runtime execution provider when --eval-val is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_trt_mot_config(args.config)
    exp_cfg = cfg["export"]
    cal_cfg = cfg["calibration"]
    trt_cfg = cfg["tensorrt"]

    if args.generate_calib:
        manifest = generate_calibration_list(
            num_images=int(cal_cfg["num_images"]),
            seed=int(cal_cfg["seed"]),
            list_path=cal_cfg["list_path"],
            manifest_path=cal_cfg["manifest_path"],
        )
        print(
            f"Generated INT8 calibration list: {manifest['list_path']} "
            f"({manifest['num_images']} images across {manifest['unique_sequences']} sequences, "
            f"overlap={manifest['forbidden_overlap']})"
        )

    if args.weights:
        imgsz = int(args.imgsz) if args.imgsz is not None else int(exp_cfg["imgsz"])
        opset = int(args.opset) if args.opset is not None else int(exp_cfg["opset"])
        sidecar = export_to_onnx(
            weights_path=args.weights,
            output_dir=exp_cfg["output_dir"],
            imgsz=imgsz,
            opset=opset,
            simplify=bool(exp_cfg["simplify"]),
            dynamic=bool(exp_cfg["dynamic"]),
            nms=False if args.nms_free else None,
            tag=args.tag,
        )
        meta = sidecar["onnx"]
        print(
            f"Exported ONNX: {sidecar['onnx_path']} "
            f"({meta['size_mb']:.2f} MB, opset={meta['opset']}, decoder={meta['decoder_type']})"
        )
        print(f"  Inputs:  {meta['inputs']}")
        print(f"  Outputs: {meta['outputs']}")
        print(f"  Sidecar: {sidecar['sidecar_path']}")

        if args.eval_val:
            report = evaluate_onnx_model(
                onnx_path=sidecar["onnx_path"],
                split="val",
                conf=float(trt_cfg["conf_thresh"]),
                iou=float(trt_cfg["iou_thresh"]),
                max_det=int(trt_cfg["max_det"]),
                provider=args.provider,
            )
            overall = report["metrics"]["overall"]
            traffic = report["metrics"]["subsets"]["traffic_vehicles"]
            lat = report["latency"]
            print(
                f"ONNX Val Parity ({lat['provider']}, imgsz={lat['imgsz']}): "
                f"mAP@0.5={overall['mAP50'] * 100:.2f}% | "
                f"mAP@0.5:0.95={overall['mAP50_95'] * 100:.2f}% | "
                f"AP_S={overall['AP_S'] * 100:.2f}% | "
                f"Traffic={traffic['mAP50'] * 100:.2f}% | "
                f"mean={lat['mean_ms']:.2f} ms ({lat['fps']:.1f} FPS)"
            )
            print(f"  Report: {report['report_path']}")
    elif not args.generate_calib:
        raise SystemExit("Specify --weights and/or --generate-calib.")


if __name__ == "__main__":
    main()
