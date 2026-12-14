#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "visdrone_trt/cmc.hpp"
#include "visdrone_trt/kalman_tracker.hpp"
#include "visdrone_trt/types.hpp"

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "Test failed at " << __FILE__ << ":" << __LINE__ << ": " << #cond \
                      << "\n";                                                                  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (false)

namespace {

bool approx(float a, float b, float tol = 1e-3f) {
    return std::fabs(a - b) <= tol;
}

void test_hungarian_assignment_optimal_and_rectangular() {
    // 3 tracks x 2 detections: row 0 -> col 1 (0.1), row 2 -> col 0 (0.2); row 1 unmatched.
    const std::vector<std::vector<float>> cost = {
        {0.8f, 0.1f},
        {0.9f, 0.9f},
        {0.2f, 0.7f},
    };
    const auto res = visdrone::trt::linear_sum_assignment(cost, 0.7f);
    REQUIRE(res.matches.size() == 2);
    REQUIRE(res.unmatched_rows.size() == 1 && res.unmatched_rows[0] == 1);
    REQUIRE(res.unmatched_cols.empty());

    bool matched_0_1 = false;
    bool matched_2_0 = false;
    for (const auto& m : res.matches) {
        if (m.first == 0 && m.second == 1) {
            matched_0_1 = true;
        }
        if (m.first == 2 && m.second == 0) {
            matched_2_0 = true;
        }
    }
    REQUIRE(matched_0_1 && matched_2_0);

    // Non-finite and over-threshold entries must be rejected cleanly.
    const std::vector<std::vector<float>> blocked = {
        {std::numeric_limits<float>::infinity(), 0.95f},
    };
    const auto res_blocked = visdrone::trt::linear_sum_assignment(blocked, 0.7f);
    REQUIRE(res_blocked.matches.empty());
    REQUIRE(res_blocked.unmatched_rows.size() == 1);
    REQUIRE(res_blocked.unmatched_cols.size() == 2);
}

void test_kalman_constant_velocity_and_cmc_warp() {
    visdrone::trt::KalmanBoxFilter kf;
    kf.init(100.0f, 100.0f, 140.0f, 140.0f);  // cx=120, cy=120, w=40, h=40

    // Train constant motion (+10 px/frame in x).
    for (int step = 1; step <= 4; ++step) {
        kf.predict();
        const float dx = 10.0f * static_cast<float>(step);
        kf.update(100.0f + dx, 100.0f, 140.0f + dx, 140.0f);
    }

    kf.predict();
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
    kf.to_xyxy(x1, y1, x2, y2);
    const float pred_cx = 0.5f * (x1 + x2);
    REQUIRE(pred_cx > 165.0f && pred_cx < 175.0f);

    // Apply synthetic camera pan (+25 in x, -10 in y).
    const cv::Matx23f warp(1.0f, 0.0f, 25.0f, 0.0f, 1.0f, -10.0f);
    kf.apply_cmc(warp);
    float wx1 = 0.0f, wy1 = 0.0f, wx2 = 0.0f, wy2 = 0.0f;
    kf.to_xyxy(wx1, wy1, wx2, wy2);
    REQUIRE(approx(0.5f * (wx1 + wx2) - pred_cx, 25.0f, 0.5f));
    REQUIRE(approx(0.5f * (wy1 + wy2) - 0.5f * (y1 + y2), -10.0f, 0.5f));
}

void test_bytetrack_two_stage_occlusion_recovery() {
    visdrone::trt::TrackerConfig cfg;
    cfg.high_conf = 0.50f;
    cfg.low_conf = 0.10f;
    cfg.match_iou = 0.30f;
    cfg.second_match_iou = 0.50f;
    cfg.min_hits = 2;
    cfg.max_age = 5;
    visdrone::trt::ByteTracker tracker(cfg);

    // Frame 1 & 2: strong car detection moving right (+4 px/frame).
    auto t1 = tracker.update({{100.0f, 100.0f, 160.0f, 140.0f, 0.90f, 3}}, nullptr, 640, 480);
    REQUIRE(t1.size() == 1);
    const int orig_id = t1[0].track_id;

    auto t2 = tracker.update({{104.0f, 100.0f, 164.0f, 140.0f, 0.88f, 3}}, nullptr, 640, 480);
    REQUIRE(t2.size() == 1 && t2[0].track_id == orig_id);

    // Frame 3: partial occlusion drops confidence to 0.22 (low_conf stage 2 should recover ID!).
    auto t3 = tracker.update({{108.0f, 100.0f, 168.0f, 140.0f, 0.22f, 3}}, nullptr, 640, 480);
    REQUIRE(t3.size() == 1);
    REQUIRE(t3[0].track_id == orig_id);

    // Frame 4: recovers back to high confidence while keeping the exact same track ID.
    auto t4 = tracker.update({{112.0f, 100.0f, 172.0f, 140.0f, 0.91f, 3}}, nullptr, 640, 480);
    REQUIRE(t4.size() == 1);
    REQUIRE(t4[0].track_id == orig_id);
}

void test_bytetrack_max_age_and_class_gating() {
    visdrone::trt::TrackerConfig cfg;
    cfg.high_conf = 0.50f;
    cfg.low_conf = 0.10f;
    cfg.max_age = 1;
    cfg.min_hits = 2;
    cfg.class_aware = true;
    visdrone::trt::ByteTracker tracker(cfg);

    // Frame 1: track ID 1 as car (class 3).
    auto f1 = tracker.update({{200.0f, 200.0f, 250.0f, 240.0f, 0.90f, 3}}, nullptr, 640, 480);
    REQUIRE(f1.size() == 1);
    const int id_car = f1[0].track_id;

    // Frame 2: overlapping pedestrian (class 0) should NOT steal car's track ID; waits for 2nd hit.
    auto f2 = tracker.update({{200.0f, 200.0f, 250.0f, 240.0f, 0.90f, 0}}, nullptr, 640, 480);
    REQUIRE(f2.empty());

    // Frame 3: second hit confirms pedestrian as a NEW track ID (!= id_car).
    auto f3 = tracker.update({{200.0f, 200.0f, 250.0f, 240.0f, 0.90f, 0}}, nullptr, 640, 480);
    REQUIRE(f3.size() == 1);
    REQUIRE(f3[0].track_id != id_car && f3[0].class_id == 0);

    // Frame 4: car missed > max_age (missed frames 2, 3, 4 -> evicted). Reappearing car gets new ID.
    auto f4 = tracker.update({{200.0f, 200.0f, 250.0f, 240.0f, 0.90f, 3}}, nullptr, 640, 480);
    REQUIRE(f4.empty());  // Newly spawned tentative track needs min_hits=2
    auto f5 = tracker.update({{200.0f, 200.0f, 250.0f, 240.0f, 0.90f, 3}}, nullptr, 640, 480);
    REQUIRE(f5.size() == 1);
    REQUIRE(f5[0].track_id > id_car && f5[0].class_id == 3);
}

cv::Mat make_textured_scene(int w, int h, float shift_x, float shift_y, int fg_x, int fg_y) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(35, 45, 50));
    // Stationary background grid / textured circles transformed by camera pan (shift_x, shift_y).
    for (int gy = -40; gy <= h + 40; gy += 36) {
        for (int gx = -40; gx <= w + 40; gx += 36) {
            const int px = static_cast<int>(std::lround(static_cast<float>(gx) + shift_x));
            const int py = static_cast<int>(std::lround(static_cast<float>(gy) + shift_y));
            const int val = ((gx * 3 + gy * 7) & 0x5F) + 90;
            cv::rectangle(
                img,
                cv::Point(px - 4, py - 4),
                cv::Point(px + 4, py + 4),
                cv::Scalar(val, 220 - val / 2, 160),
                cv::FILLED);
            cv::circle(img, cv::Point(px + 14, py + 12), 3, cv::Scalar(240, 240, 220), cv::FILLED);
        }
    }
    // Independently moving bright foreground object (masked out by detections).
    cv::rectangle(
        img, cv::Point(fg_x, fg_y), cv::Point(fg_x + 90, fg_y + 70), cv::Scalar(15, 25, 245), cv::FILLED);
    return img;
}

void test_sparse_optflow_cmc_recovers_pan_with_moving_foreground() {
    visdrone::trt::CmcConfig cfg;
    cfg.enabled = true;
    cfg.downscale = 1.0f;
    cfg.max_corners = 300;
    cfg.min_inliers = 12;
    visdrone::trt::SparseOptFlowCMC cmc(cfg);

    const cv::Mat frame0 = make_textured_scene(480, 320, 0.0f, 0.0f, 180, 110);
    const std::vector<visdrone::trt::Detection> dets0 = {
        {180.0f, 110.0f, 270.0f, 180.0f, 0.95f, 3},
    };
    const auto r0 = cmc.estimate(frame0, dets0);
    REQUIRE(!r0.valid);

    // Camera pans so static world shifts by (+12.0, -5.0) px while foreground moves (-30, +25).
    const cv::Mat frame1 = make_textured_scene(480, 320, 12.0f, -5.0f, 150, 135);
    const std::vector<visdrone::trt::Detection> dets1 = {
        {150.0f, 135.0f, 240.0f, 205.0f, 0.95f, 3},
    };
    const auto r1 = cmc.estimate(frame1, dets1);
    REQUIRE(r1.valid);
    REQUIRE(r1.num_inliers >= 12);
    REQUIRE(approx(r1.warp(0, 2), 12.0f, 1.0f));
    REQUIRE(approx(r1.warp(1, 2), -5.0f, 1.0f));
    REQUIRE(approx(r1.warp(0, 0), 1.0f, 0.05f));
    REQUIRE(approx(r1.warp(1, 1), 1.0f, 0.05f));
}

void test_sparse_optflow_cmc_downscaled_max_width() {
    visdrone::trt::CmcConfig cfg;
    cfg.enabled = true;
    cfg.downscale = 1.0f;
    cfg.max_width = 640;
    cfg.max_corners = 200;
    cfg.min_inliers = 12;
    visdrone::trt::SparseOptFlowCMC cmc(cfg);

    // 1280x720 downscales internally to 640x360; recovered translation must stay in full-res px.
    const cv::Mat frame0 = make_textured_scene(1280, 720, 0.0f, 0.0f, 520, 300);
    // Add non-periodic multi-scale landmarks so downscaled PyrLK has unique correspondences.
    auto add_landmarks = [](cv::Mat& img, float sx, float sy, int fg_x, int fg_y) {
        std::uint32_t seed = 1337U;
        auto next_u32 = [&]() -> std::uint32_t {
            seed = seed * 1664525U + 1013904223U;
            return seed;
        };
        for (int i = 0; i < 140; ++i) {
            const int x = static_cast<int>(next_u32() % 1240U) + static_cast<int>(std::lround(sx));
            const int y = static_cast<int>(next_u32() % 680U) + static_cast<int>(std::lround(sy));
            const int w = 10 + static_cast<int>(next_u32() % 28U);
            const int h = 10 + static_cast<int>(next_u32() % 28U);
            const int b = 40 + static_cast<int>(next_u32() % 180U);
            const int g = 40 + static_cast<int>(next_u32() % 180U);
            const int r = 40 + static_cast<int>(next_u32() % 180U);
            cv::rectangle(img, cv::Point(x, y), cv::Point(x + w, y + h), cv::Scalar(b, g, r), cv::FILLED);
        }
        cv::rectangle(
            img, cv::Point(fg_x, fg_y), cv::Point(fg_x + 90, fg_y + 70), cv::Scalar(15, 25, 245), cv::FILLED);
    };
    cv::Mat scene0 = frame0.clone();
    add_landmarks(scene0, 0.0f, 0.0f, 520, 300);
    const std::vector<visdrone::trt::Detection> dets0 = {
        {520.0f, 300.0f, 610.0f, 370.0f, 0.95f, 3},
    };
    const auto r0 = cmc.estimate(scene0, dets0);
    REQUIRE(!r0.valid);

    cv::Mat scene1 = make_textured_scene(1280, 720, 16.0f, -8.0f, 480, 330);
    add_landmarks(scene1, 16.0f, -8.0f, 480, 330);
    const std::vector<visdrone::trt::Detection> dets1 = {
        {480.0f, 330.0f, 570.0f, 400.0f, 0.95f, 3},
    };
    const auto r1 = cmc.estimate(scene1, dets1);
    REQUIRE(r1.valid);
    REQUIRE(r1.num_inliers >= 12);
    REQUIRE(approx(r1.warp(0, 2), 16.0f, 1.5f));
    REQUIRE(approx(r1.warp(1, 2), -8.0f, 1.5f));
}

void test_sparse_optflow_cmc_async_prev_mask_recovery() {
    visdrone::trt::CmcConfig cfg;
    cfg.enabled = true;
    cfg.downscale = 1.0f;
    cfg.max_width = 640;
    cfg.max_corners = 200;
    cfg.min_inliers = 12;
    visdrone::trt::SparseOptFlowCMC cmc(cfg);

    auto make_scene = [](float sx, float sy, int fg_x, int fg_y) {
        cv::Mat img = make_textured_scene(1280, 720, sx, sy, fg_x, fg_y);
        std::uint32_t seed = 4242U;
        auto next_u32 = [&]() -> std::uint32_t {
            seed = seed * 1664525U + 1013904223U;
            return seed;
        };
        for (int i = 0; i < 140; ++i) {
            const int x = static_cast<int>(next_u32() % 1240U) + static_cast<int>(std::lround(sx));
            const int y = static_cast<int>(next_u32() % 680U) + static_cast<int>(std::lround(sy));
            const int w = 10 + static_cast<int>(next_u32() % 28U);
            const int h = 10 + static_cast<int>(next_u32() % 28U);
            const int b = 40 + static_cast<int>(next_u32() % 180U);
            const int g = 40 + static_cast<int>(next_u32() % 180U);
            const int r = 40 + static_cast<int>(next_u32() % 180U);
            cv::rectangle(img, cv::Point(x, y), cv::Point(x + w, y + h), cv::Scalar(b, g, r), cv::FILLED);
        }
        cv::rectangle(
            img, cv::Point(fg_x, fg_y), cv::Point(fg_x + 90, fg_y + 70), cv::Scalar(15, 25, 245), cv::FILLED);
        return img;
    };

    const cv::Mat s0 = make_scene(0.0f, 0.0f, 520, 300);
    const auto r0 = cmc.estimate_using_prev_mask(s0);
    REQUIRE(!r0.valid);
    cmc.set_last_detections({{520.0f, 300.0f, 610.0f, 370.0f, 0.95f, 3}});

    const cv::Mat s1 = make_scene(16.0f, -8.0f, 480, 330);
    const auto r1 = cmc.estimate_using_prev_mask(s1);
    cmc.set_last_detections({{480.0f, 330.0f, 570.0f, 400.0f, 0.95f, 3}});
    REQUIRE(r1.valid);
    REQUIRE(r1.num_inliers >= 12);
    REQUIRE(approx(r1.warp(0, 2), 16.0f, 1.5f));
    REQUIRE(approx(r1.warp(1, 2), -8.0f, 1.5f));
}

}  // namespace

int main() {
    test_hungarian_assignment_optimal_and_rectangular();
    test_kalman_constant_velocity_and_cmc_warp();
    test_bytetrack_two_stage_occlusion_recovery();
    test_bytetrack_max_age_and_class_gating();
    test_sparse_optflow_cmc_recovers_pan_with_moving_foreground();
    test_sparse_optflow_cmc_downscaled_max_width();
    test_sparse_optflow_cmc_async_prev_mask_recovery();
    std::cout << "All visdrone_mot_unit_tests passed.\n";
    return 0;
}
