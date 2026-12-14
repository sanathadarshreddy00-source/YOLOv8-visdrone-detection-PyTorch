#include "visdrone_trt/cmc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/calib3d.hpp>
#if __has_include(<opencv2/features.hpp>)
#include <opencv2/features.hpp>
#endif
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace visdrone::trt {

namespace {

cv::Mat to_scaled_gray(const cv::Mat& input, float scale) {
    cv::Mat resized;
    if (scale < 0.999f) {
        const int new_w = std::max(16, static_cast<int>(std::lround(input.cols * scale)));
        const int new_h = std::max(16, static_cast<int>(std::lround(input.rows * scale)));
        cv::resize(input, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    } else {
        resized = input;
    }

    cv::Mat gray;
    if (resized.channels() == 1) {
        gray = (scale < 0.999f) ? resized : resized.clone();
    } else if (resized.channels() == 4) {
        cv::cvtColor(resized, gray, cv::COLOR_BGRA2GRAY);
    } else {
        cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);
    }
    return gray;
}

cv::Mat build_foreground_mask(
    const cv::Size& size,
    const std::vector<Detection>& dets,
    float scale_x,
    float scale_y,
    float dilation_px) {
    cv::Mat mask(size, CV_8UC1, cv::Scalar(255));
    if (dets.empty()) {
        return mask;
    }
    const float pad_x = std::max(0.0f, dilation_px) * scale_x;
    const float pad_y = std::max(0.0f, dilation_px) * scale_y;
    for (const auto& det : dets) {
        const int x1 = std::max(0, static_cast<int>(std::floor(det.x1 * scale_x - pad_x)));
        const int y1 = std::max(0, static_cast<int>(std::floor(det.y1 * scale_y - pad_y)));
        const int x2 = std::min(size.width - 1, static_cast<int>(std::ceil(det.x2 * scale_x + pad_x)));
        const int y2 = std::min(size.height - 1, static_cast<int>(std::ceil(det.y2 * scale_y + pad_y)));
        if (x2 >= x1 && y2 >= y1) {
            cv::rectangle(mask, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0), cv::FILLED);
        }
    }
    return mask;
}

}  // namespace

SparseOptFlowCMC::SparseOptFlowCMC(CmcConfig config) : config_(config) {}

void SparseOptFlowCMC::reset() {
    prev_gray_.release();
    prev_dets_.clear();
    has_prev_ = false;
}

CmcResult SparseOptFlowCMC::estimate(
    const cv::Mat& curr_bgr,
    const std::vector<Detection>& curr_dets) {
    return estimate_impl(curr_bgr, curr_dets, 1.0f, true);
}

CmcResult SparseOptFlowCMC::estimate_using_prev_mask(const cv::Mat& curr_bgr) {
    return estimate_impl(curr_bgr, prev_dets_, 2.0f, false);
}

void SparseOptFlowCMC::set_last_detections(const std::vector<Detection>& dets) {
    prev_dets_ = dets;
}

CmcResult SparseOptFlowCMC::estimate_impl(
    const cv::Mat& curr_bgr,
    const std::vector<Detection>& curr_mask_dets,
    float curr_dilation_mult,
    bool update_prev_dets) {
    CmcResult result;
    result.warp = identity_affine();
    if (!config_.enabled || curr_bgr.empty()) {
        return result;
    }

    const auto t0 = std::chrono::steady_clock::now();
    float scale =
        (config_.downscale > 0.05f && config_.downscale < 1.0f) ? config_.downscale : 1.0f;
    if (config_.max_width > 0 && curr_bgr.cols > 0) {
        const float max_w_scale =
            static_cast<float>(config_.max_width) / static_cast<float>(curr_bgr.cols);
        if (max_w_scale < scale) {
            scale = std::max(0.05f, max_w_scale);
        }
    }
    cv::Mat curr_gray = to_scaled_gray(curr_bgr, scale);
    const double scale_x =
        static_cast<double>(curr_gray.cols) / static_cast<double>(curr_bgr.cols);
    const double scale_y =
        static_cast<double>(curr_gray.rows) / static_cast<double>(curr_bgr.rows);

    auto finish_timing = [&]() {
        const auto t1 = std::chrono::steady_clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    if (!has_prev_ || prev_gray_.size() != curr_gray.size()) {
        prev_gray_ = std::move(curr_gray);
        if (update_prev_dets) {
            prev_dets_ = curr_mask_dets;
        }
        has_prev_ = true;
        finish_timing();
        return result;
    }

    const cv::Mat prev_mask = build_foreground_mask(
        prev_gray_.size(),
        prev_dets_,
        static_cast<float>(scale_x),
        static_cast<float>(scale_y),
        config_.mask_dilation_px);
    const cv::Mat curr_mask = build_foreground_mask(
        curr_gray.size(),
        curr_mask_dets,
        static_cast<float>(scale_x),
        static_cast<float>(scale_y),
        config_.mask_dilation_px * curr_dilation_mult);

    std::vector<cv::Point2f> prev_pts;
    cv::goodFeaturesToTrack(
        prev_gray_,
        prev_pts,
        config_.max_corners,
        config_.quality_level,
        config_.min_distance,
        prev_mask,
        config_.block_size,
        false,
        0.04);

    if (static_cast<int>(prev_pts.size()) < config_.min_inliers) {
        result.num_keypoints = static_cast<int>(prev_pts.size());
        prev_gray_ = std::move(curr_gray);
        if (update_prev_dets) {
            prev_dets_ = curr_mask_dets;
        }
        finish_timing();
        return result;
    }

    std::vector<cv::Point2f> next_pts;
    std::vector<uint8_t> status;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(
        prev_gray_,
        curr_gray,
        prev_pts,
        next_pts,
        status,
        err,
        cv::Size(21, 21),
        3);

    std::vector<cv::Point2f> prev_good;
    std::vector<cv::Point2f> curr_good;
    prev_good.reserve(prev_pts.size());
    curr_good.reserve(prev_pts.size());

    for (std::size_t i = 0; i < prev_pts.size(); ++i) {
        if (i >= status.size() || status[i] == 0) {
            continue;
        }
        const cv::Point2f& p_next = next_pts[i];
        if (!std::isfinite(p_next.x) || !std::isfinite(p_next.y)) {
            continue;
        }
        const int ix = static_cast<int>(std::lround(p_next.x));
        const int iy = static_cast<int>(std::lround(p_next.y));
        if (ix < 0 || ix >= curr_gray.cols || iy < 0 || iy >= curr_gray.rows) {
            continue;
        }
        if (curr_mask.at<uint8_t>(iy, ix) == 0) {
            continue;
        }
        prev_good.push_back(prev_pts[i]);
        curr_good.push_back(p_next);
    }

    result.num_keypoints = static_cast<int>(curr_good.size());
    if (result.num_keypoints >= config_.min_inliers) {
        cv::Mat inliers;
        cv::Mat affine = cv::estimateAffinePartial2D(
            prev_good,
            curr_good,
            inliers,
            cv::RANSAC,
            config_.ransac_reproj_thresh,
            2000,
            0.99);

        if (!affine.empty() && affine.rows == 2 && affine.cols == 3) {
            int inlier_count = 0;
            if (!inliers.empty()) {
                inlier_count = cv::countNonZero(inliers);
            }
            const double a00 = affine.at<double>(0, 0);
            const double a01 = affine.at<double>(0, 1);
            const double tx = affine.at<double>(0, 2) / scale_x;
            const double a10 = affine.at<double>(1, 0);
            const double a11 = affine.at<double>(1, 1);
            const double ty = affine.at<double>(1, 2) / scale_y;
            const double zoom_scale = std::hypot(a00, a10);

            const bool all_finite =
                std::isfinite(a00) && std::isfinite(a01) && std::isfinite(tx) &&
                std::isfinite(a10) && std::isfinite(a11) && std::isfinite(ty);
            if (all_finite && inlier_count >= config_.min_inliers && zoom_scale >= 0.75 &&
                zoom_scale <= 1.33) {
                result.warp = cv::Matx23f(
                    static_cast<float>(a00),
                    static_cast<float>(a01),
                    static_cast<float>(tx),
                    static_cast<float>(a10),
                    static_cast<float>(a11),
                    static_cast<float>(ty));
                result.valid = true;
                result.num_inliers = inlier_count;
            }
        }
    }

    prev_gray_ = std::move(curr_gray);
    if (update_prev_dets) {
        prev_dets_ = curr_mask_dets;
    }
    finish_timing();
    return result;
}

}  // namespace visdrone::trt
