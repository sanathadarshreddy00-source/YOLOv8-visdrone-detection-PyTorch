#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "visdrone_trt/trt_engine.hpp"
#include "visdrone_trt/types.hpp"

namespace fs = std::filesystem;

namespace {

double percentile_sorted(const std::vector<double>& sorted_vals, double pct) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    const double idx = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1U, sorted_vals.size() - 1U);
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

}  // namespace

int main(int argc, char** argv) {
    std::string engine_path;
    std::string image_path;
    std::string precision_str = "fp16";
    std::string output_json;
    int warmup_iters = 20;
    int benchmark_iters = 100;
    float conf_thresh = 0.001f;
    float iou_thresh = 0.7f;
    int max_det = 500;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--engine") {
            engine_path = need_val(arg);
        } else if (arg == "--image") {
            image_path = need_val(arg);
        } else if (arg == "--precision") {
            precision_str = need_val(arg);
        } else if (arg == "--warmup") {
            warmup_iters = std::stoi(need_val(arg));
        } else if (arg == "--iters") {
            benchmark_iters = std::stoi(need_val(arg));
        } else if (arg == "--conf") {
            conf_thresh = std::stof(need_val(arg));
        } else if (arg == "--iou") {
            iou_thresh = std::stof(need_val(arg));
        } else if (arg == "--max-det") {
            max_det = std::stoi(need_val(arg));
        } else if (arg == "--output-json") {
            output_json = need_val(arg);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (engine_path.empty() || image_path.empty()) {
        std::cerr << "Usage: visdrone_benchmark_cli --engine <path> --image <path> "
                     "[--precision fp16] [--warmup 20] [--iters 100]\n";
        return 2;
    }

    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Failed reading image: " << image_path << "\n";
        return 1;
    }

    visdrone::trt::TrtEngine engine;
    if (!engine.load_engine(engine_path, visdrone::trt::parse_precision(precision_str))) {
        return 1;
    }

    for (int i = 0; i < warmup_iters; ++i) {
        engine.infer(bgr, conf_thresh, iou_thresh, max_det, nullptr);
    }

    std::vector<double> pre_ms;
    std::vector<double> inf_ms;
    std::vector<double> post_ms;
    std::vector<double> tot_ms;
    pre_ms.reserve(static_cast<std::size_t>(benchmark_iters));
    inf_ms.reserve(static_cast<std::size_t>(benchmark_iters));
    post_ms.reserve(static_cast<std::size_t>(benchmark_iters));
    tot_ms.reserve(static_cast<std::size_t>(benchmark_iters));

    std::size_t last_dets = 0;
    for (int i = 0; i < benchmark_iters; ++i) {
        visdrone::trt::FrameTiming timing;
        auto dets = engine.infer(bgr, conf_thresh, iou_thresh, max_det, &timing);
        last_dets = dets.size();
        pre_ms.push_back(timing.preprocess_ms);
        inf_ms.push_back(timing.inference_ms);
        post_ms.push_back(timing.postprocess_ms);
        tot_ms.push_back(timing.total_ms);
    }

    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    std::sort(tot_ms.begin(), tot_ms.end());
    const double mean_total = mean_of(tot_ms);
    const double p50 = percentile_sorted(tot_ms, 50.0);
    const double p95 = percentile_sorted(tot_ms, 95.0);
    const double fps = mean_total > 0.0 ? 1000.0 / mean_total : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "Benchmark (" << visdrone::trt::precision_to_string(engine.info().precision)
              << ", imgsz=" << engine.info().input_size
              << ", iters=" << benchmark_iters << ", dets=" << last_dets << "): "
              << "mean=" << mean_total << " ms | p50=" << p50 << " ms | p95=" << p95
              << " ms | FPS=" << fps
              << " (pre=" << mean_of(pre_ms) << ", infer=" << mean_of(inf_ms)
              << ", post=" << mean_of(post_ms) << ")\n";

    if (!output_json.empty()) {
        fs::path out_file(output_json);
        if (out_file.has_parent_path()) {
            fs::create_directories(out_file.parent_path());
        }
        std::ofstream ofs(out_file);
        ofs << std::fixed << std::setprecision(4)
            << "{\n"
            << "  \"precision\": \"" << visdrone::trt::precision_to_string(engine.info().precision)
            << "\",\n"
            << "  \"imgsz\": " << engine.info().input_size << ",\n"
            << "  \"iters\": " << benchmark_iters << ",\n"
            << "  \"mean_ms\": " << mean_total << ",\n"
            << "  \"p50_ms\": " << p50 << ",\n"
            << "  \"p95_ms\": " << p95 << ",\n"
            << "  \"fps\": " << fps << ",\n"
            << "  \"preprocess_ms\": " << mean_of(pre_ms) << ",\n"
            << "  \"inference_ms\": " << mean_of(inf_ms) << ",\n"
            << "  \"postprocess_ms\": " << mean_of(post_ms) << "\n"
            << "}\n";
    }
    return 0;
}
