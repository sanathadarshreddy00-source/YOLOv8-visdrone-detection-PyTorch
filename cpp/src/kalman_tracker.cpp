#include "visdrone_trt/kalman_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace visdrone::trt {

namespace {

constexpr float kStdPosWeight = 1.0f / 20.0f;
constexpr float kStdVelWeight = 1.0f / 160.0f;
constexpr double kForbiddenCost = 1e6;

float compute_iou_xyxy(float ax1, float ay1, float ax2, float ay2, const Detection& b) {
    const float ix1 = std::max(ax1, b.x1);
    const float iy1 = std::max(ay1, b.y1);
    const float ix2 = std::min(ax2, b.x2);
    const float iy2 = std::min(ay2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float area_a = std::max(0.0f, ax2 - ax1) * std::max(0.0f, ay2 - ay1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

cv::Matx<float, 4, 1> xyxy_to_xyah(float x1, float y1, float x2, float y2) {
    const float w = std::max(1.0f, x2 - x1);
    const float h = std::max(1.0f, y2 - y1);
    const float cx = 0.5f * (x1 + x2);
    const float cy = 0.5f * (y1 + y2);
    return cv::Matx<float, 4, 1>(cx, cy, w / h, h);
}

std::vector<int> hungarian_min_cols(const std::vector<std::vector<double>>& cost) {
    const int n = static_cast<int>(cost.size());
    const int m = static_cast<int>(cost[0].size());
    std::vector<double> u(static_cast<std::size_t>(n + 1), 0.0);
    std::vector<double> v(static_cast<std::size_t>(m + 1), 0.0);
    std::vector<int> p(static_cast<std::size_t>(m + 1), 0);
    std::vector<int> way(static_cast<std::size_t>(m + 1), 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(
            static_cast<std::size_t>(m + 1), std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(static_cast<std::size_t>(m + 1), 0);
        do {
            used[static_cast<std::size_t>(j0)] = 1;
            const int i0 = p[static_cast<std::size_t>(j0)];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (used[static_cast<std::size_t>(j)]) {
                    continue;
                }
                const double cur =
                    cost[static_cast<std::size_t>(i0 - 1)][static_cast<std::size_t>(j - 1)] -
                    u[static_cast<std::size_t>(i0)] - v[static_cast<std::size_t>(j)];
                if (cur < minv[static_cast<std::size_t>(j)]) {
                    minv[static_cast<std::size_t>(j)] = cur;
                    way[static_cast<std::size_t>(j)] = j0;
                }
                if (minv[static_cast<std::size_t>(j)] < delta) {
                    delta = minv[static_cast<std::size_t>(j)];
                    j1 = j;
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[static_cast<std::size_t>(j)]) {
                    u[static_cast<std::size_t>(p[static_cast<std::size_t>(j)])] += delta;
                    v[static_cast<std::size_t>(j)] -= delta;
                } else {
                    minv[static_cast<std::size_t>(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[static_cast<std::size_t>(j0)] != 0);

        do {
            const int j1 = way[static_cast<std::size_t>(j0)];
            p[static_cast<std::size_t>(j0)] = p[static_cast<std::size_t>(j1)];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> row_to_col(static_cast<std::size_t>(n), -1);
    for (int j = 1; j <= m; ++j) {
        if (p[static_cast<std::size_t>(j)] > 0) {
            row_to_col[static_cast<std::size_t>(p[static_cast<std::size_t>(j)] - 1)] = j - 1;
        }
    }
    return row_to_col;
}

std::vector<std::vector<float>> build_iou_cost_matrix(
    const std::vector<KalmanBoxFilter>& kfs,
    const std::vector<int>& track_class_ids,
    const std::vector<int>& track_indices,
    const std::vector<const Detection*>& dets,
    const std::vector<int>& det_indices,
    float min_iou,
    bool class_aware) {
    std::vector<std::vector<float>> cost(
        track_indices.size(), std::vector<float>(det_indices.size(), 2.0f));
    const float max_cost = 1.0f - min_iou;
    for (std::size_t r = 0; r < track_indices.size(); ++r) {
        const int ti = track_indices[r];
        float tx1 = 0.0f;
        float ty1 = 0.0f;
        float tx2 = 0.0f;
        float ty2 = 0.0f;
        kfs[static_cast<std::size_t>(ti)].to_xyxy(tx1, ty1, tx2, ty2);
        for (std::size_t c = 0; c < det_indices.size(); ++c) {
            const Detection* det = dets[static_cast<std::size_t>(det_indices[c])];
            if (class_aware && track_class_ids[static_cast<std::size_t>(ti)] != det->class_id) {
                cost[r][c] = 2.0f;
                continue;
            }
            const float iou = compute_iou_xyxy(tx1, ty1, tx2, ty2, *det);
            const float cij = 1.0f - iou;
            cost[r][c] = (cij <= max_cost + 1e-6f) ? cij : 2.0f;
        }
    }
    return cost;
}

}  // namespace

AssignmentResult linear_sum_assignment(
    const std::vector<std::vector<float>>& cost_matrix,
    float max_cost) {
    AssignmentResult res;
    const int rows = static_cast<int>(cost_matrix.size());
    const int cols = (rows > 0) ? static_cast<int>(cost_matrix[0].size()) : 0;

    if (rows == 0 || cols == 0) {
        res.unmatched_rows.resize(static_cast<std::size_t>(rows));
        std::iota(res.unmatched_rows.begin(), res.unmatched_rows.end(), 0);
        res.unmatched_cols.resize(static_cast<std::size_t>(cols));
        std::iota(res.unmatched_cols.begin(), res.unmatched_cols.end(), 0);
        return res;
    }

    const bool transposed = rows > cols;
    const int n = transposed ? cols : rows;
    const int m = transposed ? rows : cols;
    std::vector<std::vector<double>> padded(
        static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(m), kForbiddenCost));

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float val = cost_matrix[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
            const double safe_val =
                (std::isfinite(val) && val <= max_cost) ? static_cast<double>(val) : kForbiddenCost;
            if (transposed) {
                padded[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)] = safe_val;
            } else {
                padded[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] = safe_val;
            }
        }
    }

    const std::vector<int> assign = hungarian_min_cols(padded);
    std::vector<uint8_t> row_matched(static_cast<std::size_t>(rows), 0);
    std::vector<uint8_t> col_matched(static_cast<std::size_t>(cols), 0);

    for (int i = 0; i < n; ++i) {
        const int j = assign[static_cast<std::size_t>(i)];
        if (j < 0) {
            continue;
        }
        const int orig_r = transposed ? j : i;
        const int orig_c = transposed ? i : j;
        const float orig_cost =
            cost_matrix[static_cast<std::size_t>(orig_r)][static_cast<std::size_t>(orig_c)];
        if (std::isfinite(orig_cost) && orig_cost <= max_cost) {
            res.matches.emplace_back(orig_r, orig_c);
            row_matched[static_cast<std::size_t>(orig_r)] = 1;
            col_matched[static_cast<std::size_t>(orig_c)] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (!row_matched[static_cast<std::size_t>(r)]) {
            res.unmatched_rows.push_back(r);
        }
    }
    for (int c = 0; c < cols; ++c) {
        if (!col_matched[static_cast<std::size_t>(c)]) {
            res.unmatched_cols.push_back(c);
        }
    }
    return res;
}

void KalmanBoxFilter::init(float x1, float y1, float x2, float y2) {
    const cv::Matx<float, 4, 1> z = xyxy_to_xyah(x1, y1, x2, y2);
    mean_ = StateVec::zeros();
    mean_(0, 0) = z(0, 0);
    mean_(1, 0) = z(1, 0);
    mean_(2, 0) = z(2, 0);
    mean_(3, 0) = z(3, 0);

    const float h = std::max(1.0f, z(3, 0));
    cov_ = StateCov::zeros();
    const float std_diag[8] = {
        2.0f * kStdPosWeight * h,
        2.0f * kStdPosWeight * h,
        1e-2f,
        2.0f * kStdPosWeight * h,
        10.0f * kStdVelWeight * h,
        10.0f * kStdVelWeight * h,
        1e-5f,
        10.0f * kStdVelWeight * h,
    };
    for (int i = 0; i < 8; ++i) {
        cov_(i, i) = std_diag[i] * std_diag[i];
    }
}

void KalmanBoxFilter::predict() {
    StateCov F = StateCov::eye();
    for (int i = 0; i < 4; ++i) {
        F(i, i + 4) = 1.0f;
    }

    const float h = std::max(1.0f, mean_(3, 0));
    StateCov Q = StateCov::zeros();
    const float q_std[8] = {
        kStdPosWeight * h,
        kStdPosWeight * h,
        1e-2f,
        kStdPosWeight * h,
        kStdVelWeight * h,
        kStdVelWeight * h,
        1e-5f,
        kStdVelWeight * h,
    };
    for (int i = 0; i < 8; ++i) {
        Q(i, i) = q_std[i] * q_std[i];
    }

    mean_ = F * mean_;
    if (mean_(2, 0) < 0.05f) {
        mean_(2, 0) = 0.05f;
    }
    if (mean_(3, 0) < 1.0f) {
        mean_(3, 0) = 1.0f;
    }
    cov_ = F * cov_ * F.t() + Q;
}

void KalmanBoxFilter::update(float x1, float y1, float x2, float y2) {
    const cv::Matx<float, 4, 1> z = xyxy_to_xyah(x1, y1, x2, y2);

    cv::Matx<float, 4, 8> H = cv::Matx<float, 4, 8>::zeros();
    H(0, 0) = 1.0f;
    H(1, 1) = 1.0f;
    H(2, 2) = 1.0f;
    H(3, 3) = 1.0f;

    const float h = std::max(1.0f, mean_(3, 0));
    cv::Matx<float, 4, 4> R = cv::Matx<float, 4, 4>::zeros();
    const float r_std[4] = {
        kStdPosWeight * h,
        kStdPosWeight * h,
        1e-1f,
        kStdPosWeight * h,
    };
    for (int i = 0; i < 4; ++i) {
        R(i, i) = r_std[i] * r_std[i];
    }

    const cv::Matx<float, 4, 1> y = z - (H * mean_);
    const cv::Matx<float, 4, 4> S = H * cov_ * H.t() + R;
    const cv::Matx<float, 8, 4> K = cov_ * H.t() * S.inv(cv::DECOMP_CHOLESKY);

    mean_ = mean_ + K * y;
    if (mean_(2, 0) < 0.05f) {
        mean_(2, 0) = 0.05f;
    }
    if (mean_(3, 0) < 1.0f) {
        mean_(3, 0) = 1.0f;
    }
    const StateCov I = StateCov::eye();
    cov_ = (I - K * H) * cov_;
}

void KalmanBoxFilter::apply_cmc(const cv::Matx23f& warp) {
    const float r00 = warp(0, 0);
    const float r01 = warp(0, 1);
    const float tx = warp(0, 2);
    const float r10 = warp(1, 0);
    const float r11 = warp(1, 1);
    const float ty = warp(1, 2);
    const float scale = std::max(0.5f, std::hypot(r00, r10));

    StateVec warped = mean_;
    warped(0, 0) = r00 * mean_(0, 0) + r01 * mean_(1, 0) + tx;
    warped(1, 0) = r10 * mean_(0, 0) + r11 * mean_(1, 0) + ty;
    warped(3, 0) = std::max(1.0f, scale * mean_(3, 0));
    warped(4, 0) = r00 * mean_(4, 0) + r01 * mean_(5, 0);
    warped(5, 0) = r10 * mean_(4, 0) + r11 * mean_(5, 0);
    warped(7, 0) = scale * mean_(7, 0);
    mean_ = warped;

    StateCov M = StateCov::zeros();
    M(0, 0) = r00;
    M(0, 1) = r01;
    M(1, 0) = r10;
    M(1, 1) = r11;
    M(2, 2) = 1.0f;
    M(3, 3) = scale;
    M(4, 4) = r00;
    M(4, 5) = r01;
    M(5, 4) = r10;
    M(5, 5) = r11;
    M(6, 6) = 1.0f;
    M(7, 7) = scale;
    cov_ = M * cov_ * M.t();
}

void KalmanBoxFilter::to_xyxy(float& x1, float& y1, float& x2, float& y2) const noexcept {
    const float cx = mean_(0, 0);
    const float cy = mean_(1, 0);
    const float h = std::max(1.0f, mean_(3, 0));
    const float w = std::max(1.0f, mean_(2, 0) * h);
    x1 = cx - 0.5f * w;
    y1 = cy - 0.5f * h;
    x2 = cx + 0.5f * w;
    y2 = cy + 0.5f * h;
}

ByteTracker::ByteTracker(TrackerConfig config) : config_(config) {}

void ByteTracker::reset() {
    tracks_.clear();
    next_track_id_ = 1;
    frame_idx_ = 0;
}

std::vector<Track> ByteTracker::update(
    const std::vector<Detection>& detections,
    const cv::Matx23f* cmc_warp,
    int img_w,
    int img_h) {
    ++frame_idx_;

    std::vector<const Detection*> high_dets;
    std::vector<const Detection*> low_dets;
    high_dets.reserve(detections.size());
    low_dets.reserve(detections.size());

    for (const auto& det : detections) {
        if (det.score >= config_.high_conf) {
            high_dets.push_back(&det);
        } else if (det.score >= config_.low_conf) {
            low_dets.push_back(&det);
        }
    }

    for (auto& tr : tracks_) {
        tr.kf.predict();
        if (cmc_warp != nullptr) {
            tr.kf.apply_cmc(*cmc_warp);
        }
        ++tr.age;
        ++tr.time_since_update;
    }

    std::vector<int> confirmed_pool;
    std::vector<int> unconfirmed_pool;
    for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
        if (tracks_[static_cast<std::size_t>(i)].confirmed) {
            confirmed_pool.push_back(i);
        } else {
            unconfirmed_pool.push_back(i);
        }
    }

    std::vector<KalmanBoxFilter> kfs_snapshot;
    std::vector<int> cls_snapshot;
    kfs_snapshot.reserve(tracks_.size());
    cls_snapshot.reserve(tracks_.size());
    for (const auto& tr : tracks_) {
        kfs_snapshot.push_back(tr.kf);
        cls_snapshot.push_back(tr.class_id);
    }

    std::vector<int> high_indices(high_dets.size());
    std::iota(high_indices.begin(), high_indices.end(), 0);
    std::vector<int> low_indices(low_dets.size());
    std::iota(low_indices.begin(), low_indices.end(), 0);

    // Stage 1: match confirmed tracks against high-confidence detections.
    std::vector<int> r_tracks;
    std::vector<int> rem_high;
    if (!confirmed_pool.empty() && !high_indices.empty()) {
        const auto cost_s1 = build_iou_cost_matrix(
            kfs_snapshot,
            cls_snapshot,
            confirmed_pool,
            high_dets,
            high_indices,
            config_.match_iou,
            config_.class_aware);
        const auto assign_s1 = linear_sum_assignment(cost_s1, 1.0f - config_.match_iou + 1e-6f);

        for (const auto& m : assign_s1.matches) {
            const int ti = confirmed_pool[static_cast<std::size_t>(m.first)];
            const Detection* det =
                high_dets[static_cast<std::size_t>(high_indices[static_cast<std::size_t>(m.second)])];
            auto& tr = tracks_[static_cast<std::size_t>(ti)];
            tr.kf.update(det->x1, det->y1, det->x2, det->y2);
            tr.score = det->score;
            if (!config_.class_aware) {
                tr.class_id = det->class_id;
            }
            ++tr.hits;
            tr.time_since_update = 0;
            if (tr.hits >= config_.min_hits) {
                tr.confirmed = true;
            }
        }

        for (int row_idx : assign_s1.unmatched_rows) {
            const int ti = confirmed_pool[static_cast<std::size_t>(row_idx)];
            if (tracks_[static_cast<std::size_t>(ti)].time_since_update == 1) {
                r_tracks.push_back(ti);
            }
        }
        rem_high.reserve(assign_s1.unmatched_cols.size());
        for (int col_idx : assign_s1.unmatched_cols) {
            rem_high.push_back(high_indices[static_cast<std::size_t>(col_idx)]);
        }
    } else {
        for (int ti : confirmed_pool) {
            if (tracks_[static_cast<std::size_t>(ti)].time_since_update == 1) {
                r_tracks.push_back(ti);
            }
        }
        rem_high = high_indices;
    }

    // Stage 2: match remaining previously-active confirmed tracks against low-confidence detections.
    if (!r_tracks.empty() && !low_indices.empty()) {
        const auto cost_s2 = build_iou_cost_matrix(
            kfs_snapshot,
            cls_snapshot,
            r_tracks,
            low_dets,
            low_indices,
            config_.second_match_iou,
            config_.class_aware);
        const auto assign_s2 =
            linear_sum_assignment(cost_s2, 1.0f - config_.second_match_iou + 1e-6f);

        for (const auto& m : assign_s2.matches) {
            const int ti = r_tracks[static_cast<std::size_t>(m.first)];
            const Detection* det = low_dets[static_cast<std::size_t>(low_indices[static_cast<std::size_t>(m.second)])];
            auto& tr = tracks_[static_cast<std::size_t>(ti)];
            tr.kf.update(det->x1, det->y1, det->x2, det->y2);
            tr.score = det->score;
            ++tr.hits;
            tr.time_since_update = 0;
        }
    }

    // Stage 3: match unconfirmed tentative tracks against remaining high-confidence detections.
    std::vector<int> unmatched_high = rem_high;
    if (!unconfirmed_pool.empty() && !rem_high.empty()) {
        const auto cost_s3 = build_iou_cost_matrix(
            kfs_snapshot,
            cls_snapshot,
            unconfirmed_pool,
            high_dets,
            rem_high,
            config_.unconfirmed_match_iou,
            config_.class_aware);
        const auto assign_s3 =
            linear_sum_assignment(cost_s3, 1.0f - config_.unconfirmed_match_iou + 1e-6f);

        for (const auto& m : assign_s3.matches) {
            const int ti = unconfirmed_pool[static_cast<std::size_t>(m.first)];
            const Detection* det = high_dets[static_cast<std::size_t>(rem_high[static_cast<std::size_t>(m.second)])];
            auto& tr = tracks_[static_cast<std::size_t>(ti)];
            tr.kf.update(det->x1, det->y1, det->x2, det->y2);
            tr.score = det->score;
            ++tr.hits;
            tr.time_since_update = 0;
            if (tr.hits >= config_.min_hits) {
                tr.confirmed = true;
            }
        }

        unmatched_high.clear();
        for (int col_idx : assign_s3.unmatched_cols) {
            unmatched_high.push_back(rem_high[static_cast<std::size_t>(col_idx)]);
        }
    }

    // Remove dead confirmed tracks and missed unconfirmed tracks before spawning new ones.
    std::vector<TrackState> kept;
    kept.reserve(tracks_.size() + unmatched_high.size());
    for (auto& tr : tracks_) {
        if (!tr.confirmed && tr.time_since_update > 0) {
            continue;
        }
        if (tr.time_since_update > config_.max_age) {
            continue;
        }
        kept.push_back(std::move(tr));
    }

    // Initialize new tracks for unmatched high-confidence detections.
    for (int hi : unmatched_high) {
        const Detection* det = high_dets[static_cast<std::size_t>(hi)];
        if (det->score < config_.new_track_conf) {
            continue;
        }
        TrackState fresh;
        fresh.track_id = next_track_id_++;
        fresh.class_id = det->class_id;
        fresh.score = det->score;
        fresh.hits = 1;
        fresh.age = 1;
        fresh.time_since_update = 0;
        fresh.confirmed = (frame_idx_ == 1) || (config_.min_hits <= 1);
        fresh.kf.init(det->x1, det->y1, det->x2, det->y2);
        kept.push_back(std::move(fresh));
    }

    tracks_ = std::move(kept);

    std::vector<Track> active;
    active.reserve(tracks_.size());
    for (const auto& tr : tracks_) {
        if (!tr.confirmed || tr.time_since_update != 0) {
            continue;
        }
        Track out;
        out.track_id = tr.track_id;
        out.class_id = tr.class_id;
        out.score = tr.score;
        out.hits = tr.hits;
        out.age = tr.age;
        out.time_since_update = tr.time_since_update;
        out.confirmed = tr.confirmed;
        tr.kf.to_xyxy(out.x1, out.y1, out.x2, out.y2);
        if (img_w > 0 && img_h > 0) {
            const float fw = static_cast<float>(img_w);
            const float fh = static_cast<float>(img_h);
            out.x1 = std::max(0.0f, std::min(out.x1, fw));
            out.y1 = std::max(0.0f, std::min(out.y1, fh));
            out.x2 = std::max(out.x1, std::min(out.x2, fw));
            out.y2 = std::max(out.y1, std::min(out.y2, fh));
        }
        if ((out.x2 - out.x1) >= 1.0f && (out.y2 - out.y1) >= 1.0f) {
            active.push_back(out);
        }
    }

    std::sort(active.begin(), active.end(), [](const Track& a, const Track& b) {
        return a.track_id < b.track_id;
    });
    return active;
}

}  // namespace visdrone::trt
