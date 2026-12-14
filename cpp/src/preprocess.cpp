#include "visdrone_trt/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace visdrone::trt {

cv::Mat letterbox_bgr(
    const cv::Mat& image_bgr,
    int target_size,
    LetterboxMeta* meta,
    int pad_value) {
    if (image_bgr.empty() || image_bgr.channels() != 3) {
        throw std::invalid_argument("letterbox_bgr expects a non-empty 3-channel BGR image.");
    }
    if (target_size <= 0) {
        throw std::invalid_argument("target_size must be positive.");
    }

    const int orig_w = image_bgr.cols;
    const int orig_h = image_bgr.rows;
    const float ratio = std::min(
        static_cast<float>(target_size) / static_cast<float>(orig_h),
        static_cast<float>(target_size) / static_cast<float>(orig_w));

    const int new_w = static_cast<int>(std::lround(static_cast<double>(orig_w) * ratio));
    const int new_h = static_cast<int>(std::lround(static_cast<double>(orig_h) * ratio));

    const double dw = static_cast<double>(target_size - new_w) / 2.0;
    const double dh = static_cast<double>(target_size - new_h) / 2.0;

    cv::Mat resized;
    if (orig_w != new_w || orig_h != new_h) {
        cv::resize(image_bgr, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    } else {
        resized = image_bgr;
    }

    const int top = static_cast<int>(std::lround(dh - 0.1));
    const int bottom = static_cast<int>(std::lround(dh + 0.1));
    const int left = static_cast<int>(std::lround(dw - 0.1));
    const int right = static_cast<int>(std::lround(dw + 0.1));

    cv::Mat padded;
    cv::copyMakeBorder(
        resized,
        padded,
        top,
        bottom,
        left,
        right,
        cv::BORDER_CONSTANT,
        cv::Scalar(pad_value, pad_value, pad_value));

    if (meta != nullptr) {
        meta->ratio = ratio;
        meta->pad_x = left;
        meta->pad_y = top;
        meta->orig_w = orig_w;
        meta->orig_h = orig_h;
        meta->target_size = target_size;
    }
    return padded;
}

void preprocess_bgr_to_nchw(
    const cv::Mat& image_bgr,
    int target_size,
    float* dst_nchw,
    LetterboxMeta* meta) {
    if (dst_nchw == nullptr) {
        throw std::invalid_argument("dst_nchw must not be null.");
    }

    cv::Mat padded = letterbox_bgr(image_bgr, target_size, meta, 114);
    const int height = padded.rows;
    const int width = padded.cols;
    const std::size_t plane_size = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);

    float* dst_r = dst_nchw;
    float* dst_g = dst_nchw + plane_size;
    float* dst_b = dst_nchw + 2U * plane_size;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < height; ++y) {
        const auto* row = padded.ptr<cv::Vec3b>(y);
        const std::size_t row_offset = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const cv::Vec3b& px = row[x];
            const std::size_t idx = row_offset + static_cast<std::size_t>(x);
            dst_r[idx] = static_cast<float>(px[2]) * kInv255;
            dst_g[idx] = static_cast<float>(px[1]) * kInv255;
            dst_b[idx] = static_cast<float>(px[0]) * kInv255;
        }
    }
}

}  // namespace visdrone::trt
