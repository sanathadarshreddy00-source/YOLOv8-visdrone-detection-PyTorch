"""Generate visual proof figures and comparison GIFs for README.md under ``docs/assets/``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visdrone.data.convert import VisDroneConverter
from visdrone.evaluation.mot_metrics import load_visdrone_mot_file
from visdrone.utils.paths import PROJECT_ROOT, load_paths

matplotlib.use("Agg")

ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

# Clean distinct palette per VisDrone class (RGB).
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (56, 189, 248),  # pedestrian - sky blue
    1: (167, 139, 250),  # people - violet
    2: (251, 146, 60),  # bicycle - orange
    3: (34, 197, 94),  # car - emerald
    4: (250, 204, 21),  # van - amber
    5: (244, 63, 94),  # truck - rose
    6: (232, 121, 249),  # tricycle - fuchsia
    7: (249, 115, 22),  # awning-tricycle - dark orange
    8: (20, 184, 166),  # bus - teal
    9: (248, 113, 113),  # motor - coral
}


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic vivid RGB color per track ID."""
    return (
        int((track_id * 67 + 55) % 200 + 45),
        int((track_id * 131 + 85) % 200 + 45),
        int((track_id * 197 + 105) % 200 + 45),
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_dense_val_image(
    detections: dict[str, dict[str, Any]],
    val_img_dir: Path,
    conf_thresh: float = 0.30,
) -> tuple[str, Path, np.ndarray, np.ndarray, np.ndarray]:
    """Select a crisp 16:9 DET-val frame with high small-object traffic/pedestrian density."""
    best_score = -1.0
    best_item: tuple[str, Path, np.ndarray, np.ndarray, np.ndarray] | None = None

    for stem, rec in detections.items():
        scores = np.asarray(rec["scores"], dtype=np.float64)
        mask = scores >= conf_thresh
        n_kept = int(mask.sum())
        if n_kept < 45 or n_kept > 110:
            continue
        cls_ids = np.asarray(rec["class_ids"], dtype=np.int64)[mask]
        boxes = np.asarray(rec["boxes_xyxy"], dtype=np.float64)[mask]
        n_classes = len(set(cls_ids.tolist()))
        img_path = val_img_dir / f"{stem}.jpg"
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            w, _h = im.size
        if w < 1200:
            continue
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        small_frac = float((areas < 32.0**2).mean())
        rank_score = n_kept + 8.0 * n_classes + 25.0 * small_frac
        if rank_score > best_score:
            best_score = rank_score
            best_item = (stem, img_path, boxes, scores[mask], cls_ids)

    if best_item is None:
        raise RuntimeError("Could not find a suitable DET-val frame in TRT predictions JSON.")
    return best_item


def _find_densest_roi(
    boxes: np.ndarray,
    img_w: int,
    img_h: int,
    roi_w: int = 380,
    roi_h: int = 230,
) -> tuple[int, int, int, int]:
    """Find a dense sub-region inside the frame for the magnified small-object inset."""
    centers_x = 0.5 * (boxes[:, 0] + boxes[:, 2])
    centers_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
    best_count = -1
    best_box = (img_w // 4, img_h // 4, img_w // 4 + roi_w, img_h // 4 + roi_h)

    for x0 in range(40, max(41, img_w - roi_w - 40), 40):
        for y0 in range(40, max(41, img_h - roi_h - 40), 40):
            x1, y1 = x0 + roi_w, y0 + roi_h
            in_roi = (centers_x >= x0) & (centers_x <= x1) & (centers_y >= y0) & (centers_y <= y1)
            cnt = int(in_roi.sum())
            if cnt > best_count:
                best_count = cnt
                best_box = (x0, y0, x1, y1)
    return best_box


def build_stage1_detection_proof() -> Path:
    """Create Stage 1 detection proof + locked DET-test-dev per-class AP figure."""
    paths = load_paths()
    val_img_dir = paths.dataset / "images" / "val"
    preds_path = PROJECT_ROOT / "runs/detect/exports/r2_e2e_fp16_val_preds.json"
    test_metrics_path = (
        PROJECT_ROOT
        / "runs/detect/eval"
        / "r2_yolo26s_e2e_1280_test_dev_trt_fp16_test_dev_trt_fp16_20261214_130502"
        / "metrics.json"
    )

    preds = _load_json(preds_path)["detections"]
    stem, img_path, boxes, scores, cls_ids = _pick_dense_val_image(preds, val_img_dir)
    test_report = _load_json(test_metrics_path)

    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    roi = _find_densest_roi(boxes, img_w, img_h)

    fig = plt.figure(figsize=(14.5, 7.2), dpi=150, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.05, 1.0], wspace=0.14)

    # Left: full frame with boxes and ROI callout.
    ax_full = fig.add_subplot(gs[:, 0])
    ax_full.imshow(rgb)
    for (x1, y1, x2, y2), cid in zip(boxes, cls_ids, strict=True):
        color = tuple(c / 255.0 for c in CLASS_COLORS.get(int(cid), (255, 255, 255)))
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor=color, facecolor="none"
        )
        ax_full.add_patch(rect)

    rx1, ry1, rx2, ry2 = roi
    roi_patch = patches.Rectangle(
        (rx1, ry1),
        rx2 - rx1,
        ry2 - ry1,
        linewidth=2.4,
        edgecolor="#facc15",
        linestyle="--",
        facecolor="none",
    )
    ax_full.add_patch(roi_patch)
    ax_full.text(
        18,
        img_h - 22,
        f"{stem} ({img_w}x{img_h}) | {len(boxes)} detections @ conf >= 0.30",
        color="white",
        fontsize=9,
        fontweight="bold",
        bbox={"facecolor": "#0f172a", "alpha": 0.85, "pad": 4, "edgecolor": "none"},
    )
    ax_full.set_title(
        "Stage 1: YOLO26s (1280px FP16) Full-Frame Urban Aerial Detection",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_full.axis("off")

    # Top-right: zoomed ROI showing dense tiny-object detections clearly.
    ax_zoom = fig.add_subplot(gs[0, 1])
    crop = rgb[ry1:ry2, rx1:rx2]
    ax_zoom.imshow(crop)
    placed_labels: list[tuple[float, float]] = []
    for (x1, y1, x2, y2), sc, cid in sorted(
        zip(boxes, scores, cls_ids, strict=True), key=lambda item: float(item[1]), reverse=True
    ):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            continue
        color = tuple(c / 255.0 for c in CLASS_COLORS.get(int(cid), (255, 255, 255)))
        rect = patches.Rectangle(
            (x1 - rx1, y1 - ry1),
            x2 - x1,
            y2 - y1,
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
        )
        ax_zoom.add_patch(rect)
        lx = max(2.0, x1 - rx1)
        ly = max(10.0, y1 - ry1 - 3.0)
        overlaps_label = any(
            abs(lx - px) < 52.0 and abs(ly - py) < 13.0 for px, py in placed_labels
        )
        if (x2 - x1) >= 18 and sc >= 0.40 and not overlaps_label:
            placed_labels.append((lx, ly))
            name = VisDroneConverter.CLASS_NAMES[int(cid)]
            ax_zoom.text(
                lx,
                ly,
                f"{name} {sc:.2f}",
                color="white",
                fontsize=7.2,
                fontweight="bold",
                bbox={"facecolor": "#0f172a", "alpha": 0.78, "pad": 1.3, "edgecolor": "none"},
            )
    ax_zoom.set_title("Magnified Dense Crop (Yellow ROI)", fontsize=10.5, fontweight="bold", pad=6)
    ax_zoom.axis("off")

    # Bottom-right: locked DET-test-dev per-class AP@0.5 bar chart.
    ax_bar = fig.add_subplot(gs[1, 1])
    per_cls = test_report["metrics"]["per_class"]
    target_classes = ["car", "bus", "truck", "motor", "van", "pedestrian"]
    ap50_vals = [per_cls[c]["ap50"] * 100.0 for c in target_classes]
    y_pos = np.arange(len(target_classes))
    bar_colors = [
        tuple(c / 255.0 for c in CLASS_COLORS[VisDroneConverter.CLASS_NAMES.index(cls_name)])
        for cls_name in target_classes
    ]

    bars = ax_bar.barh(y_pos, ap50_vals, color=bar_colors, height=0.62, edgecolor="#1e293b", lw=0.6)
    ax_bar.set_yticks(y_pos, [c.capitalize() for c in target_classes], fontsize=9.5)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 98)
    ax_bar.set_xlabel("Locked DET-test-dev AP@0.5 (%)", fontsize=9.5)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    for bar, val in zip(bars, ap50_vals, strict=True):
        ax_bar.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )
    overall = test_report["metrics"]["overall"]
    subsets = test_report["metrics"]["subsets"]
    ax_bar.set_title(
        f"Held-Out DET-test-dev: {overall['mAP50'] * 100:.1f}% mAP@0.5 | "
        f"Traffic {subsets['traffic_vehicles']['mAP50'] * 100:.1f}%",
        fontsize=10.0,
        fontweight="bold",
        pad=6,
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.09, hspace=0.28, wspace=0.14)
    out_path = ASSETS_DIR / "stage1_detection_proof.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_stage2_tensorrt_pareto() -> Path:
    """Create Stage 2 TensorRT accuracy-vs-FPS Pareto and latency breakdown chart."""
    eval_root = PROJECT_ROOT / "runs/detect/eval"
    runs_spec = [
        ("R2 TRT FP16", "r2_yolo26s_e2e_1280_val_trt_fp16_20261214_113409", "#16a34a", "*", 220),
        ("R2 TRT FP32", "r2_yolo26s_e2e_1280_val_trt_fp32_20261214_113749", "#2563eb", "o", 95),
        ("R2 ONNX CUDA", "r2_yolo26s_e2e_1280_val_onnx_20261214_085505", "#0284c7", "s", 85),
        ("R2 PyTorch", "r2_colab-2_val_20261213_204927", "#64748b", "^", 95),
        ("R1 TRT FP16", "r1_yolo11s_1280_val_trt_fp16_20261214_121405", "#8b5cf6", "D", 85),
        ("R2 SAHI Tiled", "r2_colab-2_val_tiled_20261213_205311", "#f59e0b", "P", 95),
        ("R2 e2e INT8", "r2_yolo26s_e2e_1280_val_trt_int8_20261214_115211", "#ef4444", "X", 95),
        ("R2 raw INT8", "r2_yolo26s_raw_1280_val_trt_int8_20261214_120658", "#dc2626", "v", 85),
        ("R1 INT8", "r1_yolo11s_1280_val_trt_int8_20261214_122736", "#b91c1c", "<", 85),
    ]

    records: dict[str, dict[str, Any]] = {}
    for label, dirname, _, _, _ in runs_spec:
        records[label] = _load_json(eval_root / dirname / "metrics.json")

    fig, (ax_pareto, ax_lat) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150, facecolor="#ffffff")

    # Shaded sweet spot (>= 30 FPS and >= 52% mAP@0.5).
    ax_pareto.axvspan(30.0, 62.0, ymin=0.45, ymax=1.0, color="#dcfce7", alpha=0.5, zorder=0)
    ax_pareto.axvline(30.0, color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.7)
    ax_pareto.text(30.8, 47.6, "30 FPS Real-Time Floor ->", fontsize=8.5, color="#15803d")

    label_offsets = {
        "R2 TRT FP16": (-5.5, -2.3),
        "R2 TRT FP32": (1.0, 0.7),
        "R2 ONNX CUDA": (-4.0, 1.0),
        "R2 PyTorch": (-11.0, -2.3),
        "R1 TRT FP16": (1.2, -0.5),
        "R2 SAHI Tiled": (1.2, -0.8),
        "R2 e2e INT8": (-8.5, -2.1),
        "R2 raw INT8": (-8.5, -2.0),
        "R1 INT8": (1.3, 0.5),
    }

    for label, _, color, marker, size in runs_spec:
        rec = records[label]
        fps = float(rec["latency"]["fps"])
        map50 = float(rec["metrics"]["overall"]["mAP50"]) * 100.0
        ax_pareto.scatter(
            fps,
            map50,
            c=color,
            marker=marker,
            s=size,
            edgecolors="#0f172a",
            linewidths=0.9,
            zorder=4,
        )
        dx, dy = label_offsets[label]
        fontweight = "bold" if label == "R2 TRT FP16" else "normal"
        ax_pareto.annotate(
            f"{label}\n({fps:.1f} FPS, {map50:.1f}%)",
            xy=(fps, map50),
            xytext=(fps + dx, map50 + dy),
            fontsize=8.0,
            fontweight=fontweight,
            color="#0f172a",
        )

    ax_pareto.set_xlim(0.0, 62.0)
    ax_pareto.set_ylim(37.0, 59.0)
    ax_pareto.set_xlabel("End-to-End Throughput on RTX 3060 (FPS, 1280px batch=1)", fontsize=9.5)
    ax_pareto.set_ylabel("VisDrone2019-DET-val mAP@0.5 (%)", fontsize=9.5)
    ax_pareto.set_title(
        "Accuracy vs. Speed Pareto Frontier (1280px)", fontsize=11, fontweight="bold"
    )
    ax_pareto.grid(True, linestyle="--", alpha=0.35)
    ax_pareto.spines["top"].set_visible(False)
    ax_pareto.spines["right"].set_visible(False)

    # Right panel: stacked stage latency (PyTorch total vs TRT FP32 vs TRT FP16).
    stage_names = ["R2 PyTorch\n(Native)", "R2 TRT FP32\n(C++17)", "R2 TRT FP16\n(Selected)"]
    r2_pt = records["R2 PyTorch"]["latency"]
    r2_fp32 = records["R2 TRT FP32"]["latency"]
    r2_fp16 = records["R2 TRT FP16"]["latency"]

    pre_vals = [0.0, r2_fp32["stage_ms"]["preprocess_ms"], r2_fp16["stage_ms"]["preprocess_ms"]]
    inf_vals = [
        r2_pt["mean_ms"],
        r2_fp32["stage_ms"]["inference_ms"],
        r2_fp16["stage_ms"]["inference_ms"],
    ]
    post_vals = [
        0.0,
        r2_fp32["stage_ms"]["postprocess_ms"],
        r2_fp16["stage_ms"]["postprocess_ms"],
    ]
    totals = [r2_pt["mean_ms"], r2_fp32["mean_ms"], r2_fp16["mean_ms"]]

    x = np.arange(len(stage_names))
    width = 0.50
    ax_lat.bar(x, pre_vals, width, label="CPU Letterbox Preprocess", color="#38bdf8")
    ax_lat.bar(x, inf_vals, width, bottom=pre_vals, label="Forward / Inference", color="#2563eb")
    bottom_post = np.asarray(pre_vals) + np.asarray(inf_vals)
    ax_lat.bar(
        x, post_vals, width, bottom=bottom_post, label="Decode / Postprocess", color="#22c55e"
    )
    ax_lat.axhline(
        33.33, color="#dc2626", linestyle="--", linewidth=1.4, label="30 FPS Frame Budget"
    )

    for idx, tot in enumerate(totals):
        fps_lbl = 1000.0 / tot
        ax_lat.text(
            idx,
            tot + 0.9,
            f"{tot:.2f} ms\n({fps_lbl:.1f} FPS)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
        )

    # Annotate 13.9 ms headroom clearly above the 33.3 ms dashed line with arrow to gap.
    ax_lat.annotate(
        "13.9 ms headroom\nfor MOT + CMC",
        xy=(2.0, 28.5),
        xytext=(2.0, 35.8),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#15803d",
        arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 1.3},
        bbox={"facecolor": "#dcfce7", "edgecolor": "#16a34a", "boxstyle": "round,pad=0.3"},
    )

    ax_lat.set_xticks(x, stage_names, fontsize=9.5)
    ax_lat.set_ylim(0, 48.0)
    ax_lat.set_ylabel("Mean Latency per Frame (ms)", fontsize=9.5)
    ax_lat.set_title(
        "Per-Frame Latency Breakdown (RTX 3060, 1280px)", fontsize=11, fontweight="bold"
    )
    ax_lat.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.35)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = ASSETS_DIR / "stage2_tensorrt_pareto.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _pick_panning_window(
    seq_no_cmc: Any,
    seq_with_cmc: Any,
    window_len: int = 80,
) -> tuple[int, int]:
    """Select the panning window with maximum ID-churn reduction from CMC."""
    fids = sorted(set(seq_no_cmc.frames) | set(seq_with_cmc.frames))
    if len(fids) <= window_len:
        return fids[0], fids[-1]

    best_gain = -1
    best_pair = (fids[0], fids[window_len - 1])
    for start_idx in range(0, len(fids) - window_len + 1, 5):
        sub_fids = fids[start_idx : start_idx + window_len]
        ids_no: set[int] = set()
        ids_cmc: set[int] = set()
        box_count = 0
        for fid in sub_fids:
            if fid in seq_no_cmc.frames:
                ids_no.update(seq_no_cmc.frames[fid].track_ids.tolist())
            if fid in seq_with_cmc.frames:
                ids_cmc.update(seq_with_cmc.frames[fid].track_ids.tolist())
                box_count += len(seq_with_cmc.frames[fid].boxes_xyxy)
        # Require active objects plus large ID churn reduction.
        gain = (len(ids_no) - len(ids_cmc)) * 10 + min(box_count // 100, 30)
        if gain > best_gain:
            best_gain = gain
            best_pair = (sub_fids[0], sub_fids[-1])
    return best_pair


def build_stage3_cmc_ablation_gif() -> Path:
    """Create side-by-side Without CMC vs. With Async CMC tracking comparison GIF."""
    paths = load_paths()
    seq_name = "uav0000339_00001_v"
    seq_dir = paths.vid_val_sequences / seq_name
    no_cmc = load_visdrone_mot_file(
        PROJECT_ROOT / "runs/mot/vid_val_no_cmc" / f"{seq_name}.txt", is_gt=False
    )
    with_cmc = load_visdrone_mot_file(
        PROJECT_ROOT / "runs/mot/vid_val_with_cmc_async" / f"{seq_name}.txt", is_gt=False
    )

    f_start, f_end = _pick_panning_window(no_cmc, with_cmc, window_len=80)
    sampled_fids = list(range(f_start, f_end + 1, 2))[:40]
    frame_files = sorted(seq_dir.glob("*.jpg"))
    font = ImageFont.load_default()

    panel_w, panel_h = 480, 270
    header_h = 34
    canvas_w, canvas_h = panel_w * 2, panel_h + header_h
    gif_frames: list[Image.Image] = []

    seen_no: set[int] = set()
    seen_cmc: set[int] = set()

    for fid in sampled_fids:
        img_path = frame_files[fid - 1]
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            panel_base = im.convert("RGB").resize((panel_w, panel_h), Image.Resampling.BILINEAR)

        sx = panel_w / orig_w
        sy = panel_h / orig_h

        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(15, 23, 42))
        left_panel = panel_base.copy()
        right_panel = panel_base.copy()

        for panel_img, seq_data, seen_ids in (
            (left_panel, no_cmc, seen_no),
            (right_panel, with_cmc, seen_cmc),
        ):
            draw = ImageDraw.Draw(panel_img)
            fdata = seq_data.frames.get(fid)
            if fdata is not None:
                for (x1, y1, x2, y2), tid in zip(fdata.boxes_xyxy, fdata.track_ids, strict=True):
                    seen_ids.add(int(tid))
                    color = _track_color(int(tid))
                    px1, py1, px2, py2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
                    draw.rectangle([px1, py1, px2, py2], outline=color, width=2)
                    draw.text(
                        (px1 + 1, max(0.0, py1 - 10.0)), f"#{int(tid)}", fill=color, font=font
                    )

        canvas.paste(left_panel, (0, header_h))
        canvas.paste(right_panel, (panel_w, header_h))
        hdr = ImageDraw.Draw(canvas)
        hdr.line([(panel_w, 0), (panel_w, canvas_h)], fill=(255, 255, 255), width=2)
        hdr.text(
            (10, 10),
            f"Without CMC | Frame {fid} | Cumulative Track IDs: {len(seen_no)}",
            fill=(248, 113, 113),
            font=font,
        )
        hdr.text(
            (panel_w + 10, 10),
            f"With Async Optical-Flow CMC | Frame {fid} | Cumulative IDs: {len(seen_cmc)}",
            fill=(74, 222, 128),
            font=font,
        )
        gif_frames.append(canvas.quantize(colors=96, method=Image.Quantize.FASTOCTREE))

    out_path = ASSETS_DIR / "stage3_cmc_ablation.gif"
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=95,
        loop=0,
        optimize=True,
    )
    return out_path


def build_stage3_cmc_metrics() -> Path:
    """Create Stage 3 MOT ablation bars + latency progression chart."""
    ablation = _load_json(PROJECT_ROOT / "runs/mot/vid_val_ablation_async.json")
    t_no = _load_json(PROJECT_ROOT / "runs/mot/vid_val_no_cmc/timing_summary.json")
    t_seq_05 = _load_json(PROJECT_ROOT / "runs/mot/vid_val_with_cmc/timing_summary.json")
    t_seq_640 = _load_json(PROJECT_ROOT / "runs/mot/vid_val_with_cmc_640/timing_summary.json")
    t_async = _load_json(PROJECT_ROOT / "runs/mot/vid_val_with_cmc_async/timing_summary.json")

    base_m5 = ablation["baseline_no_cmc"]["slices"]["mot_5"]
    async_m5 = ablation["primary"]["slices"]["mot_5"]

    fig, (ax_mot, ax_lat) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150, facecolor="#ffffff")

    # Left panel: mot_5 accuracy gains from CMC.
    metric_keys = ["HOTA", "IDF1", "AssA", "MOTA"]
    no_vals = [base_m5[k] * 100.0 for k in metric_keys]
    cmc_vals = [async_m5[k] * 100.0 for k in metric_keys]
    x = np.arange(len(metric_keys))
    w = 0.34

    b1 = ax_mot.bar(x - w / 2, no_vals, w, label="Without CMC", color="#94a3b8")
    b2 = ax_mot.bar(x + w / 2, cmc_vals, w, label="With Async CMC (640px)", color="#16a34a")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax_mot.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.9,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

    ax_mot.text(
        0.68,
        0.90,
        f"IDSW: {base_m5['IDSW']} -> {async_m5['IDSW']} (-63.0%)",
        transform=ax_mot.transAxes,
        ha="center",
        fontsize=9.2,
        fontweight="bold",
        color="#15803d",
        bbox={"facecolor": "#dcfce7", "edgecolor": "#16a34a", "boxstyle": "round,pad=0.35"},
    )
    ax_mot.set_xticks(x, metric_keys, fontsize=10)
    ax_mot.set_ylim(0, 84)
    ax_mot.set_ylabel("VisDrone2019-VID-val Score (%)", fontsize=9.5)
    ax_mot.set_title(
        "Tracking Quality (mot_5: 72,690 GT across 7 Sequences)", fontsize=10.5, fontweight="bold"
    )
    ax_mot.legend(loc="upper left", fontsize=8.5)
    ax_mot.grid(axis="y", linestyle="--", alpha=0.35)
    ax_mot.spines["top"].set_visible(False)
    ax_mot.spines["right"].set_visible(False)

    # Right panel: wall-clock latency progression.
    labels = [
        "No CMC\n(31.3 FPS)",
        "Seq 0.5x + MP4\n(11.0 FPS)",
        "Seq CMC 640px\n(21.5 FPS)",
        "Async CMC 640px\n(25.7 FPS mean)",
    ]
    means = [t_no["mean_ms"], t_seq_05["mean_ms"], t_seq_640["mean_ms"], t_async["mean_ms"]]
    p50s = [t_no["p50_ms"], t_seq_05["p50_ms"], t_seq_640["p50_ms"], t_async["p50_ms"]]
    colors = ["#64748b", "#ef4444", "#f59e0b", "#16a34a"]

    x2 = np.arange(len(labels))
    ax_lat.bar(x2, means, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.7)
    ax_lat.scatter(x2, p50s, color="#0f172a", zorder=5, s=45, label="Median (p50) ms")
    ax_lat.axhline(
        33.33, color="#dc2626", linestyle="--", linewidth=1.3, label="30 FPS Target (33.3 ms)"
    )

    for idx, (m_val, p_val) in enumerate(zip(means, p50s, strict=True)):
        top_y = max(m_val, p_val) + 2.2
        ax_lat.text(
            idx,
            top_y,
            f"mean: {m_val:.1f} ms\np50: {p_val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx == 3 else "normal",
            color="#0f172a",
        )

    ax_lat.set_xticks(x2, labels, fontsize=8.8)
    ax_lat.set_ylim(0, 118)
    ax_lat.set_ylabel("Wall-Clock Frame Time (ms)", fontsize=9.5)
    ax_lat.set_title(
        "CMC Optimization Progression (2,846 Frames, RTX 3060)", fontsize=10.5, fontweight="bold"
    )
    ax_lat.legend(loc="upper right", fontsize=8.2)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.35)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = ASSETS_DIR / "stage3_cmc_metrics.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        build_stage1_detection_proof(),
        build_stage2_tensorrt_pareto(),
        build_stage3_cmc_ablation_gif(),
        build_stage3_cmc_metrics(),
    ]
    for path in outputs:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"Generated: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
