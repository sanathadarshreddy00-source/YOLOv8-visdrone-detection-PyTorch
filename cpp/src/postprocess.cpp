#include "visdrone_trt/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visdrone::trt {

namespace {

inline float clamp_coord(float val, float upper) {
    if (val < 0.0f) {
        return 0.0f;
    }
    if (val > upper) {
        return upper;
    }
    return val;
}

inline Detection unmap_and_clip(const Detection& det, const LetterboxMeta& meta) {
    const float inv_ratio = 1.0f / meta.ratio;
    const float max_w = static_cast<float>(meta.orig_w);
    const float max_h = static_cast<float>(meta.orig_h);

    Detection out = det;
    out.x1 = clamp_coord((det.x1 - static_cast<float>(meta.pad_x)) * inv_ratio, max_w);
    out.y1 = clamp_coord((det.y1 - static_cast<float>(meta.pad_y)) * inv_ratio, max_h);
    out.x2 = clamp_coord((det.x2 - static_cast<float>(meta.pad_x)) * inv_ratio, max_w);
    out.y2 = clamp_coord((det.y2 - static_cast<float>(meta.pad_y)) * inv_ratio, max_h);
    return out;
}

}  // namespace

DecoderType infer_decoder_type(const std::vector<int64_t>& output_shape) {
    if (output_shape.size() == 3 && output_shape[2] == 6) {
        return DecoderType::kYoloEnd2End;
    }
    if (output_shape.size() == 3 && output_shape[1] >= 5 && output_shape[1] <= 100 &&
        output_shape[2] > output_shape[1]) {
        return DecoderType::kYoloRawNms;
    }
    return DecoderType::kUnknown;
}

float compute_iou(const Detection& a, const Detection& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);

    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }

    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float denom = std::max(area_a + area_b - inter, 1e-12f);
    return inter / denom;
}

std::vector<Detection> nms_classwise(
    std::vector<Detection> detections,
    float iou_thresh,
    int max_det) {
    if (detections.empty() || max_det <= 0) {
        return {};
    }

    std::stable_sort(
        detections.begin(),
        detections.end(),
        [](const Detection& a, const Detection& b) { return a.score > b.score; });

    std::vector<bool> suppressed(detections.size(), false);
    std::vector<Detection> kept;
    kept.reserve(std::min(detections.size(), static_cast<std::size_t>(max_det)));

    for (std::size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        const Detection& anchor = detections[i];
        kept.push_back(anchor);
        if (static_cast<int>(kept.size()) >= max_det) {
            break;
        }
        for (std::size_t j = i + 1; j < detections.size(); ++j) {
            if (suppressed[j] || detections[j].class_id != anchor.class_id) {
                continue;
            }
            if (compute_iou(anchor, detections[j]) >= iou_thresh) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}

std::vector<Detection> decode_yolo_end2end(
    const float* raw_output,
    int num_dets,
    const LetterboxMeta& meta,
    float conf_thresh,
    int max_det) {
    if (raw_output == nullptr || num_dets <= 0 || max_det <= 0) {
        return {};
    }

    std::vector<Detection> filtered;
    filtered.reserve(static_cast<std::size_t>(std::min(num_dets, max_det)));

    for (int i = 0; i < num_dets; ++i) {
        const float* row = raw_output + static_cast<std::size_t>(i) * 6U;
        const float score = row[4];
        if (!std::isfinite(score) || score < conf_thresh) {
            continue;
        }
        Detection det;
        det.x1 = row[0];
        det.y1 = row[1];
        det.x2 = row[2];
        det.y2 = row[3];
        det.score = score;
        det.class_id = static_cast<int>(std::lround(row[5]));
        filtered.push_back(unmap_and_clip(det, meta));
    }

    std::stable_sort(
        filtered.begin(),
        filtered.end(),
        [](const Detection& a, const Detection& b) { return a.score > b.score; });

    if (static_cast<int>(filtered.size()) > max_det) {
        filtered.resize(static_cast<std::size_t>(max_det));
    }
    return filtered;
}

std::vector<Detection> decode_yolo_raw_nms(
    const float* raw_output,
    int num_channels,
    int num_anchors,
    const LetterboxMeta& meta,
    float conf_thresh,
    float iou_thresh,
    int max_det) {
    if (raw_output == nullptr || num_channels < 5 || num_anchors <= 0 || max_det <= 0) {
        return {};
    }

    const int num_classes = num_channels - 4;
    const std::size_t stride = static_cast<std::size_t>(num_anchors);
    std::vector<Detection> candidates;
    candidates.reserve(256U);

    for (int anchor = 0; anchor < num_anchors; ++anchor) {
        const std::size_t a_idx = static_cast<std::size_t>(anchor);
        int best_cls = 0;
        float best_score = raw_output[4U * stride + a_idx];
        for (int cls = 1; cls < num_classes; ++cls) {
            const float s = raw_output[static_cast<std::size_t>(4 + cls) * stride + a_idx];
            if (s > best_score) {
                best_score = s;
                best_cls = cls;
            }
        }
        if (!std::isfinite(best_score) || best_score < conf_thresh) {
            continue;
        }

        const float cx = raw_output[0U * stride + a_idx];
        const float cy = raw_output[1U * stride + a_idx];
        const float w = raw_output[2U * stride + a_idx];
        const float h = raw_output[3U * stride + a_idx];
        const float half_w = 0.5f * w;
        const float half_h = 0.5f * h;

        Detection det;
        det.x1 = cx - half_w;
        det.y1 = cy - half_h;
        det.x2 = cx + half_w;
        det.y2 = cy + half_h;
        det.score = best_score;
        det.class_id = best_cls;
        candidates.push_back(det);
    }

    std::vector<Detection> kept = nms_classwise(std::move(candidates), iou_thresh, max_det);
    for (Detection& det : kept) {
        det = unmap_and_clip(det, meta);
    }
    return kept;
}

std::vector<Detection> decode_output(
    const float* raw_output,
    const std::vector<int64_t>& output_shape,
    DecoderType decoder_type,
    const LetterboxMeta& meta,
    float conf_thresh,
    float iou_thresh,
    int max_det) {
    if (output_shape.size() != 3 || output_shape[0] != 1) {
        throw std::invalid_argument("decode_output expects a batch=1 3D output tensor shape.");
    }
    if (decoder_type == DecoderType::kYoloEnd2End) {
        return decode_yolo_end2end(
            raw_output, static_cast<int>(output_shape[1]), meta, conf_thresh, max_det);
    }
    if (decoder_type == DecoderType::kYoloRawNms) {
        return decode_yolo_raw_nms(
            raw_output,
            static_cast<int>(output_shape[1]),
            static_cast<int>(output_shape[2]),
            meta,
            conf_thresh,
            iou_thresh,
            max_det);
    }
    throw std::invalid_argument("Unsupported DecoderType in decode_output.");
}

}  // namespace visdrone::trt
