#pragma once

#include <cstdint>
#include <vector>

#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

/// Infer YOLO decoder layout from TensorRT output tensor shape.
DecoderType infer_decoder_type(const std::vector<int64_t>& output_shape);

/// Compute Intersection-over-Union between two pixel ``xyxy`` detections.
float compute_iou(const Detection& a, const Detection& b);

/// Apply class-wise greedy NMS sorted by descending confidence score.
std::vector<Detection> nms_classwise(
    std::vector<Detection> detections,
    float iou_thresh,
    int max_det);

/// Decode ``(1, K, 6)`` end-to-end YOLO output ``[x1, y1, x2, y2, score, class_id]``.
std::vector<Detection> decode_yolo_end2end(
    const float* raw_output,
    int num_dets,
    const LetterboxMeta& meta,
    float conf_thresh,
    int max_det);

/// Decode ``(1, 4+nc, N)`` raw YOLO anchor grid and run class-wise NMS.
std::vector<Detection> decode_yolo_raw_nms(
    const float* raw_output,
    int num_channels,
    int num_anchors,
    const LetterboxMeta& meta,
    float conf_thresh,
    float iou_thresh,
    int max_det);

/// Unified decoder dispatcher using TensorRT output shape metadata.
std::vector<Detection> decode_output(
    const float* raw_output,
    const std::vector<int64_t>& output_shape,
    DecoderType decoder_type,
    const LetterboxMeta& meta,
    float conf_thresh,
    float iou_thresh,
    int max_det);

}  // namespace visdrone::trt
