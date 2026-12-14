#pragma once

#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

/// ByteTrack + Kalman hyper-parameters (aligned with ``configs/trt_mot.yaml``).
struct TrackerConfig {
    float high_conf = 0.50f;
    float low_conf = 0.10f;
    float new_track_conf = 0.50f;
    float match_iou = 0.30f;
    float second_match_iou = 0.50f;
    float unconfirmed_match_iou = 0.30f;
    int max_age = 30;
    int min_hits = 3;
    bool class_aware = true;
};

/// Active multi-object track emitted by ``ByteTracker::update``.
struct Track {
    int track_id = -1;
    int class_id = -1;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int hits = 0;
    int age = 0;
    int time_since_update = 0;
    bool confirmed = false;
};

/// Result of rectangular minimum-cost linear sum assignment (Hungarian algorithm).
struct AssignmentResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_rows;
    std::vector<int> unmatched_cols;
};

/// Solve minimum-cost bipartite matching, discarding pairs whose cost exceeds ``max_cost``.
AssignmentResult linear_sum_assignment(
    const std::vector<std::vector<float>>& cost_matrix,
    float max_cost);

/// 8-state constant-velocity Kalman filter tracking ``(cx, cy, aspect, h, vx, vy, va, vh)``.
class KalmanBoxFilter {
public:
    using StateVec = cv::Matx<float, 8, 1>;
    using StateCov = cv::Matx<float, 8, 8>;

    void init(float x1, float y1, float x2, float y2);
    void predict();
    void update(float x1, float y1, float x2, float y2);

    /// Compensate predicted box center, scale, and velocity for inter-frame camera motion.
    void apply_cmc(const cv::Matx23f& warp);

    /// Read current bounding box estimate as ``(x1, y1, x2, y2)``.
    void to_xyxy(float& x1, float& y1, float& x2, float& y2) const noexcept;

    const StateVec& state() const noexcept { return mean_; }
    const StateCov& covariance() const noexcept { return cov_; }

private:
    StateVec mean_ = StateVec::zeros();
    StateCov cov_ = StateCov::zeros();
};

/// Two-stage high/low-confidence ByteTrack multi-object tracker with optional CMC warping.
class ByteTracker {
public:
    explicit ByteTracker(TrackerConfig config = {});

    /// Reset all track states and ID counter for a new video sequence.
    void reset();

    /// Advance one frame: predict + warp active tracks, associate high/low dets, manage lifecycle.
    std::vector<Track> update(
        const std::vector<Detection>& detections,
        const cv::Matx23f* cmc_warp = nullptr,
        int img_w = 0,
        int img_h = 0);

    const TrackerConfig& config() const noexcept { return config_; }

private:
    struct TrackState {
        int track_id = -1;
        int class_id = -1;
        float score = 0.0f;
        int hits = 0;
        int age = 0;
        int time_since_update = 0;
        bool confirmed = false;
        KalmanBoxFilter kf;
    };

    TrackerConfig config_;
    std::vector<TrackState> tracks_;
    int next_track_id_ = 1;
    int frame_idx_ = 0;
};

}  // namespace visdrone::trt
