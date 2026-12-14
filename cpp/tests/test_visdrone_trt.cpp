#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <opencv2/core.hpp>

#include "visdrone_trt/postprocess.hpp"
#include "visdrone_trt/preprocess.hpp"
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

bool approx(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

void test_letterbox_and_preprocess_geometry() {
    cv::Mat img(765, 1360, CV_8UC3, cv::Scalar(0, 0, 255));  // pure red BGR
    visdrone::trt::LetterboxMeta meta;
    cv::Mat padded = visdrone::trt::letterbox_bgr(img, 1280, &meta);

    REQUIRE(padded.rows == 1280 && padded.cols == 1280);
    REQUIRE(approx(meta.ratio, 1280.0f / 1360.0f));
    REQUIRE(meta.pad_x == 0);
    REQUIRE(meta.pad_y == 280);
    REQUIRE(meta.orig_w == 1360 && meta.orig_h == 765);

    const cv::Vec3b border_px = padded.at<cv::Vec3b>(0, 0);
    REQUIRE(border_px[0] == 114 && border_px[1] == 114 && border_px[2] == 114);

    std::vector<float> nchw(3U * 1280U * 1280U, 0.0f);
    visdrone::trt::preprocess_bgr_to_nchw(img, 1280, nchw.data(), &meta);

    const std::size_t plane = 1280U * 1280U;
    const std::size_t active_idx = 500U * 1280U + 500U;
    REQUIRE(approx(nchw[active_idx], 1.0f));              // R plane == 1.0
    REQUIRE(approx(nchw[plane + active_idx], 0.0f));      // G plane == 0.0
    REQUIRE(approx(nchw[2U * plane + active_idx], 0.0f)); // B plane == 0.0
}

void test_decode_yolo_end2end() {
    visdrone::trt::LetterboxMeta meta;
    meta.ratio = 1280.0f / 1360.0f;
    meta.pad_x = 0;
    meta.pad_y = 280;
    meta.orig_w = 1360;
    meta.orig_h = 765;
    meta.target_size = 1280;

    // 3 detections: high-conf car, below-threshold pedestrian, clamped overflow box.
    std::vector<float> raw = {
        100.0f, 380.0f, 200.0f, 480.0f, 0.92f, 3.0f,
        10.0f,  300.0f, 40.0f,  340.0f, 0.05f, 0.0f,
        1200.0f, 990.0f, 1400.0f, 1200.0f, 0.70f, 4.0f,
    };

    auto dets = visdrone::trt::decode_yolo_end2end(raw.data(), 3, meta, 0.1f, 500);
    REQUIRE(dets.size() == 2);
    REQUIRE(dets[0].class_id == 3 && approx(dets[0].score, 0.92f));
    REQUIRE(approx(dets[0].x1, 100.0f / meta.ratio, 1e-2f));
    REQUIRE(approx(dets[0].y1, (380.0f - 280.0f) / meta.ratio, 1e-2f));
    REQUIRE(dets[1].class_id == 4);
    REQUIRE(approx(dets[1].x2, 1360.0f));
    REQUIRE(approx(dets[1].y2, 765.0f));
}

void test_decode_yolo_raw_nms() {
    visdrone::trt::LetterboxMeta meta;
    meta.ratio = 1280.0f / 1360.0f;
    meta.pad_x = 0;
    meta.pad_y = 280;
    meta.orig_w = 1360;
    meta.orig_h = 765;
    meta.target_size = 1280;

    const int channels = 14;
    const int anchors = 4;
    std::vector<float> raw(static_cast<std::size_t>(channels * anchors), 0.0f);
    auto set_val = [&](int ch, int a, float v) {
        raw[static_cast<std::size_t>(ch * anchors + a)] = v;
    };

    // Anchor 0: car (cls 3) score 0.90
    set_val(0, 0, 150.0f);
    set_val(1, 0, 430.0f);
    set_val(2, 0, 100.0f);
    set_val(3, 0, 100.0f);
    set_val(4 + 3, 0, 0.90f);

    // Anchor 1: overlapping car (cls 3) score 0.60 -> suppressed
    set_val(0, 1, 154.0f);
    set_val(1, 1, 432.0f);
    set_val(2, 1, 100.0f);
    set_val(3, 1, 100.0f);
    set_val(4 + 3, 1, 0.60f);

    // Anchor 2: overlapping van (cls 4) score 0.75 -> kept (different class)
    set_val(0, 2, 150.0f);
    set_val(1, 2, 430.0f);
    set_val(2, 2, 100.0f);
    set_val(3, 2, 100.0f);
    set_val(4 + 4, 2, 0.75f);

    // Anchor 3: low score below threshold
    set_val(0, 3, 500.0f);
    set_val(1, 3, 500.0f);
    set_val(2, 3, 40.0f);
    set_val(3, 3, 40.0f);
    set_val(4 + 0, 3, 0.02f);

    auto dets = visdrone::trt::decode_yolo_raw_nms(
        raw.data(), channels, anchors, meta, 0.1f, 0.5f, 500);
    REQUIRE(dets.size() == 2);
    REQUIRE(dets[0].class_id == 3 && approx(dets[0].score, 0.90f));
    REQUIRE(dets[1].class_id == 4 && approx(dets[1].score, 0.75f));
    REQUIRE(approx(dets[0].x1, 100.0f / meta.ratio, 1e-2f));
}

void test_infer_decoder_type() {
    REQUIRE(
        visdrone::trt::infer_decoder_type({1, 1000, 6}) ==
        visdrone::trt::DecoderType::kYoloEnd2End);
    REQUIRE(
        visdrone::trt::infer_decoder_type({1, 14, 33600}) ==
        visdrone::trt::DecoderType::kYoloRawNms);
    REQUIRE(visdrone::trt::infer_decoder_type({1, 10}) == visdrone::trt::DecoderType::kUnknown);
}

}  // namespace

int main() {
    test_letterbox_and_preprocess_geometry();
    test_decode_yolo_end2end();
    test_decode_yolo_raw_nms();
    test_infer_decoder_type();
    std::cout << "All visdrone_trt unit tests passed.\n";
    return 0;
}
