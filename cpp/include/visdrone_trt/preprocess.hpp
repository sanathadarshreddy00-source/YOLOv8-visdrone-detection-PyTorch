#pragma once

#include <opencv2/core.hpp>

#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

/// Resize and pad a BGR image identically to Ultralytics ``LetterBox(auto=False)``.
cv::Mat letterbox_bgr(
    const cv::Mat& image_bgr,
    int target_size,
    LetterboxMeta* meta,
    int pad_value = 114);

/// Letterbox a BGR image and write normalized planar RGB ``[0, 1]`` float32 NCHW to ``dst_nchw``.
/// ``dst_nchw`` must hold at least ``3 * target_size * target_size`` floats.
void preprocess_bgr_to_nchw(
    const cv::Mat& image_bgr,
    int target_size,
    float* dst_nchw,
    LetterboxMeta* meta);

}  // namespace visdrone::trt
