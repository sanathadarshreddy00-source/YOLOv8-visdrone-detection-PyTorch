#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>

#include "visdrone_trt/trt_engine.hpp"
#include "visdrone_trt/types.hpp"

namespace fs = std::filesystem;

namespace {

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (char ch : s) {
        switch (ch) {
            case '\\':
                oss << "\\\\";
                break;
            case '"':
                oss << "\\\"";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                oss << ch;
                break;
        }
    }
    return oss.str();
}

std::string lower_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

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

std::string query_gpu_name() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        return std::string(prop.name);
    }
    return "cuda";
}

void print_usage() {
    std::cout
        << "Usage: visdrone_infer_cli --engine <path> [options]\n"
        << "  --onnx <path>          Build engine from ONNX if --engine does not exist\n"
        << "  --engine <path>        Path to TensorRT .engine plan (required)\n"
        << "  --precision <p>        fp32 | fp16 | int8 (default: fp16)\n"
        << "  --workspace-mb <int>   TensorRT builder workspace MB (default: 2048)\n"
        << "  --calib-list <path>    Calibration image list for INT8\n"
        << "  --calib-cache <path>   Calibration cache file path for INT8\n"
        << "  --project-root <path>  Repo root for resolving relative calib paths\n"
        << "  --images-dir <path>    Directory of images to run inference on\n"
        << "  --output-json <path>   Output JSON predictions & latency report\n"
        << "  --conf <float>         Confidence threshold (default: 0.001)\n"
        << "  --iou <float>          NMS IoU threshold (default: 0.7)\n"
        << "  --max-det <int>        Max detections per image (default: 500)\n"
        << "  --warmup <int>         Warmup image count (default: 10)\n"
        << "  --build-only           Only build engine and exit\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string onnx_path;
    std::string engine_path;
    std::string precision_str = "fp16";
    std::size_t workspace_mb = 2048;
    std::string calib_list_path;
    std::string calib_cache_path;
    std::string project_root;
    std::string images_dir;
    std::string output_json;
    float conf_thresh = 0.001f;
    float iou_thresh = 0.7f;
    int max_det = 500;
    int warmup_images = 10;
    bool build_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--onnx") {
            onnx_path = need_val(arg);
        } else if (arg == "--engine") {
            engine_path = need_val(arg);
        } else if (arg == "--precision") {
            precision_str = need_val(arg);
        } else if (arg == "--workspace-mb") {
            workspace_mb = static_cast<std::size_t>(std::stoul(need_val(arg)));
        } else if (arg == "--calib-list") {
            calib_list_path = need_val(arg);
        } else if (arg == "--calib-cache") {
            calib_cache_path = need_val(arg);
        } else if (arg == "--project-root") {
            project_root = need_val(arg);
        } else if (arg == "--images-dir") {
            images_dir = need_val(arg);
        } else if (arg == "--output-json") {
            output_json = need_val(arg);
        } else if (arg == "--conf") {
            conf_thresh = std::stof(need_val(arg));
        } else if (arg == "--iou") {
            iou_thresh = std::stof(need_val(arg));
        } else if (arg == "--max-det") {
            max_det = std::stoi(need_val(arg));
        } else if (arg == "--warmup") {
            warmup_images = std::stoi(need_val(arg));
        } else if (arg == "--build-only") {
            build_only = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (engine_path.empty()) {
        print_usage();
        return 2;
    }

    const auto precision = visdrone::trt::parse_precision(precision_str);
    if (!fs::exists(engine_path)) {
        if (onnx_path.empty()) {
            std::cerr << "Engine does not exist and --onnx was not supplied.\n";
            return 1;
        }
        visdrone::trt::BuildOptions opts;
        opts.precision = precision;
        opts.workspace_mb = workspace_mb;
        opts.calib_list_path = calib_list_path;
        opts.calib_cache_path =
            calib_cache_path.empty() ? (engine_path + ".calib.cache") : calib_cache_path;
        opts.project_root = project_root;
        if (!visdrone::trt::TrtEngine::build_engine_from_onnx(onnx_path, engine_path, opts)) {
            return 1;
        }
    }

    visdrone::trt::TrtEngine engine;
    if (!engine.load_engine(engine_path, precision)) {
        std::cerr << "Failed to load engine: " << engine_path << "\n";
        return 1;
    }

    const auto& info = engine.info();
    std::cout << "Loaded engine: " << info.engine_path
              << " | precision=" << visdrone::trt::precision_to_string(info.precision)
              << " | decoder=" << visdrone::trt::decoder_to_string(info.decoder_type)
              << " | imgsz=" << info.input_size << "\n";

    if (build_only) {
        return 0;
    }
    if (images_dir.empty() || output_json.empty()) {
        std::cerr << "--images-dir and --output-json are required unless --build-only is set.\n";
        return 2;
    }

    std::vector<fs::path> image_paths;
    for (const auto& entry : fs::directory_iterator(images_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string ext = lower_ext(entry.path());
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
            image_paths.push_back(entry.path());
        }
    }
    std::sort(image_paths.begin(), image_paths.end());
    if (image_paths.empty()) {
        std::cerr << "No images found in " << images_dir << "\n";
        return 1;
    }

    const int warm_n = std::min(std::max(0, warmup_images), static_cast<int>(image_paths.size()));
    for (int i = 0; i < warm_n; ++i) {
        cv::Mat bgr = cv::imread(image_paths[static_cast<std::size_t>(i)].string(), cv::IMREAD_COLOR);
        if (!bgr.empty()) {
            engine.infer(bgr, conf_thresh, iou_thresh, max_det, nullptr);
        }
    }

    struct ImageOutput {
        std::string image_id;
        std::vector<visdrone::trt::Detection> dets;
    };
    std::vector<ImageOutput> all_outputs;
    all_outputs.reserve(image_paths.size());

    std::vector<double> pre_ms;
    std::vector<double> inf_ms;
    std::vector<double> post_ms;
    std::vector<double> tot_ms;
    pre_ms.reserve(image_paths.size());
    inf_ms.reserve(image_paths.size());
    post_ms.reserve(image_paths.size());
    tot_ms.reserve(image_paths.size());

    for (const auto& p : image_paths) {
        cv::Mat bgr = cv::imread(p.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) {
            std::cerr << "Failed reading image: " << p << "\n";
            return 1;
        }
        visdrone::trt::FrameTiming timing;
        auto dets = engine.infer(bgr, conf_thresh, iou_thresh, max_det, &timing);
        all_outputs.push_back({p.stem().string(), std::move(dets)});
        pre_ms.push_back(timing.preprocess_ms);
        inf_ms.push_back(timing.inference_ms);
        post_ms.push_back(timing.postprocess_ms);
        tot_ms.push_back(timing.total_ms);
    }

    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    std::vector<double> tot_sorted = tot_ms;
    std::sort(tot_sorted.begin(), tot_sorted.end());
    const double mean_total = mean_of(tot_ms);
    const double p50 = percentile_sorted(tot_sorted, 50.0);
    const double p95 = percentile_sorted(tot_sorted, 95.0);
    const double fps = mean_total > 0.0 ? 1000.0 / mean_total : 0.0;
    const std::string gpu_name = query_gpu_name();

    fs::path out_file(output_json);
    if (out_file.has_parent_path()) {
        fs::create_directories(out_file.parent_path());
    }
    std::ofstream ofs(out_file);
    if (!ofs.is_open()) {
        std::cerr << "Failed opening output JSON: " << output_json << "\n";
        return 1;
    }

    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"runtime\": \"tensorrt\",\n";
    ofs << "  \"engine\": \"" << json_escape(info.engine_path) << "\",\n";
    ofs << "  \"precision\": \"" << visdrone::trt::precision_to_string(info.precision) << "\",\n";
    ofs << "  \"decoder_type\": \"" << visdrone::trt::decoder_to_string(info.decoder_type)
        << "\",\n";
    ofs << "  \"imgsz\": " << info.input_size << ",\n";
    ofs << "  \"conf\": " << conf_thresh << ",\n";
    ofs << "  \"iou\": " << iou_thresh << ",\n";
    ofs << "  \"max_det\": " << max_det << ",\n";
    ofs << "  \"latency\": {\n";
    ofs << "    \"num_images\": " << image_paths.size() << ",\n";
    ofs << "    \"warmup_images\": " << warm_n << ",\n";
    ofs << "    \"batch_size\": 1,\n";
    ofs << "    \"imgsz\": " << info.input_size << ",\n";
    ofs << "    \"mean_ms\": " << mean_total << ",\n";
    ofs << "    \"p50_ms\": " << p50 << ",\n";
    ofs << "    \"p95_ms\": " << p95 << ",\n";
    ofs << "    \"fps\": " << fps << ",\n";
    ofs << "    \"stage_ms\": {\n";
    ofs << "      \"preprocess_ms\": " << mean_of(pre_ms) << ",\n";
    ofs << "      \"inference_ms\": " << mean_of(inf_ms) << ",\n";
    ofs << "      \"postprocess_ms\": " << mean_of(post_ms) << "\n";
    ofs << "    },\n";
    ofs << "    \"device\": \"cuda\",\n";
    ofs << "    \"gpu_name\": \"" << json_escape(gpu_name) << "\"\n";
    ofs << "  },\n";
    ofs << "  \"detections\": {\n";
    for (std::size_t idx = 0; idx < all_outputs.size(); ++idx) {
        const auto& item = all_outputs[idx];
        ofs << "    \"" << json_escape(item.image_id) << "\": {\n";
        ofs << "      \"boxes_xyxy\": [";
        for (std::size_t j = 0; j < item.dets.size(); ++j) {
            const auto& d = item.dets[j];
            if (j > 0) {
                ofs << ", ";
            }
            ofs << "[" << d.x1 << ", " << d.y1 << ", " << d.x2 << ", " << d.y2 << "]";
        }
        ofs << "],\n";
        ofs << "      \"scores\": [";
        for (std::size_t j = 0; j < item.dets.size(); ++j) {
            if (j > 0) {
                ofs << ", ";
            }
            ofs << item.dets[j].score;
        }
        ofs << "],\n";
        ofs << "      \"class_ids\": [";
        for (std::size_t j = 0; j < item.dets.size(); ++j) {
            if (j > 0) {
                ofs << ", ";
            }
            ofs << item.dets[j].class_id;
        }
        ofs << "]\n";
        ofs << "    }" << (idx + 1U < all_outputs.size() ? "," : "") << "\n";
    }
    ofs << "  }\n";
    ofs << "}\n";

    std::cout << std::fixed << std::setprecision(2)
              << "TensorRT inference complete (" << image_paths.size() << " images): "
              << "mean=" << mean_total << " ms | p50=" << p50 << " ms | p95=" << p95
              << " ms | FPS=" << fps
              << " (pre=" << mean_of(pre_ms) << ", infer=" << mean_of(inf_ms)
              << ", post=" << mean_of(post_ms) << ")\n";
    return 0;
}
