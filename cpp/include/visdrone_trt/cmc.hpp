#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

/// Parameters for Sparse Optical-Flow + RANSAC Affine Camera Motion Compensation.
struct CmcConfig {
    bool enabled = true;
    float downscale = 0.5f;
    int max_width = 640;
    int max_corners = 200;
    double quality_level = 0.01;
    double min_distance = 10.0;
    int block_size = 3;
    double ransac_reproj_thresh = 3.0;
    int min_inliers = 8;
    float mask_dilation_px = 4.0f;
};

/// Result of a single inter-frame camera motion estimate in full-resolution pixel space.
struct CmcResult {
    cv::Matx23f warp = cv::Matx23f(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
    bool valid = false;
    int num_keypoints = 0;
    int num_inliers = 0;
    double elapsed_ms = 0.0;
};

/// Return the 2x3 identity affine transform matrix.
inline cv::Matx23f identity_affine() noexcept {
    return cv::Matx23f(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
}

/// Estimates frame-to-frame camera ego-motion using background keypoints + PyrLK + RANSAC.
class SparseOptFlowCMC {
public:
    explicit SparseOptFlowCMC(CmcConfig config = {});

    /// Clear previous frame cache (call when starting a new sequence).
    void reset();

    /// Estimate the 2x3 partial-affine transform mapping prev-frame pixels into curr-frame pixels.
    CmcResult estimate(const cv::Mat& curr_bgr, const std::vector<Detection>& curr_dets);

    /// Async-safe CMC: reuse dilated prev_dets_ on curr_bgr so CMC can run concurrently with GPU infer.
    CmcResult estimate_using_prev_mask(const cv::Mat& curr_bgr);

    /// Update stored detections after concurrent GPU inference completes for the current frame.
    void set_last_detections(const std::vector<Detection>& dets);

    const CmcConfig& config() const noexcept { return config_; }

private:
    CmcResult estimate_impl(
        const cv::Mat& curr_bgr,
        const std::vector<Detection>& curr_mask_dets,
        float curr_dilation_mult,
        bool update_prev_dets);

    CmcConfig config_;
    cv::Mat prev_gray_;
    std::vector<Detection> prev_dets_;
    bool has_prev_ = false;
};

}  // namespace visdrone::trt
