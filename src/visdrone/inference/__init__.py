"""Inference runners for video, image sequences, and tiled detection."""

from .tiling import (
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
from .video_runner import compile_frames_to_video, run_video_inference

__all__ = [
    "TileBox",
    "TilingConfig",
    "collect_tiled_predictions",
    "compile_frames_to_video",
    "compute_tile_grid",
    "fuse_detections_nms",
    "fuse_detections_wbf",
    "fuse_tile_detections",
    "remap_tile_boxes",
    "run_video_inference",
    "tiling_config_from_dict",
]
