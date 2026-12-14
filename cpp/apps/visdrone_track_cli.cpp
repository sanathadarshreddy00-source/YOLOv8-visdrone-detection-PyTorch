#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "visdrone_trt/cmc.hpp"
#include "visdrone_trt/kalman_tracker.hpp"
#include "visdrone_trt/trt_engine.hpp"
#include "visdrone_trt/types.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::array<const char*, 10> kClassNames = {
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
};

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

std::string lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool is_image_file(const fs::path& p) {
    const std::string ext = lower_str(p.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

bool is_video_file(const fs::path& p) {
    const std::string ext = lower_str(p.extension().string());
    return ext == ".mp4" || ext == ".avi" || ext == ".mov" || ext == ".mkv";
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

cv::Scalar color_for_id(int track_id) {
    const int r = (track_id * 67 + 40) % 215 + 40;
    const int g = (track_id * 131 + 70) % 215 + 40;
    const int b = (track_id * 197 + 90) % 215 + 40;
    return cv::Scalar(b, g, r);
}

void draw_tracks(cv::Mat& frame, const std::vector<visdrone::trt::Track>& tracks) {
    for (const auto& tr : tracks) {
        const cv::Scalar color = color_for_id(tr.track_id);
        const cv::Point p1(static_cast<int>(tr.x1), static_cast<int>(tr.y1));
        const cv::Point p2(static_cast<int>(tr.x2), static_cast<int>(tr.y2));
        cv::rectangle(frame, p1, p2, color, 2);

        const char* cls_name =
            (tr.class_id >= 0 && tr.class_id < static_cast<int>(kClassNames.size()))
                ? kClassNames[static_cast<std::size_t>(tr.class_id)]
                : "obj";
        std::ostringstream lbl;
        lbl << "#" << tr.track_id << " " << cls_name;
        const int ty = std::max(14, p1.y - 4);
        cv::putText(
            frame,
            lbl.str(),
            cv::Point(p1.x, ty),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv::LINE_AA);
    }
}

struct SequenceTimingStats {
    std::string name;
    int num_frames = 0;
    int total_tracks_emitted = 0;
    int cmc_valid_frames = 0;
    std::vector<double> pre_ms;
    std::vector<double> infer_ms;
    std::vector<double> post_ms;
    std::vector<double> cmc_ms;
    std::vector<double> track_ms;
    std::vector<double> total_ms;
};

struct FrameSource {
    bool is_video = false;
    std::vector<fs::path> image_paths;
    cv::VideoCapture cap;
    std::size_t next_idx = 0;

    bool open(const fs::path& input_path) {
        if (fs::is_directory(input_path)) {
            is_video = false;
            for (const auto& entry : fs::directory_iterator(input_path)) {
                if (entry.is_regular_file() && is_image_file(entry.path())) {
                    image_paths.push_back(entry.path());
                }
            }
            std::sort(image_paths.begin(), image_paths.end());
            return !image_paths.empty();
        }
        if (fs::is_regular_file(input_path) && is_video_file(input_path)) {
            is_video = true;
            return cap.open(input_path.string());
        }
        return false;
    }

    bool next_frame(cv::Mat& out_bgr) {
        if (is_video) {
            return cap.read(out_bgr) && !out_bgr.empty();
        }
        while (next_idx < image_paths.size()) {
            out_bgr = cv::imread(image_paths[next_idx++].string(), cv::IMREAD_COLOR);
            if (!out_bgr.empty()) {
                return true;
            }
        }
        return false;
    }
};

bool run_sequence(
    const std::string& seq_name,
    const fs::path& input_path,
    const fs::path& output_dir,
    visdrone::trt::TrtEngine& engine,
    const visdrone::trt::TrackerConfig& tracker_cfg,
    const visdrone::trt::CmcConfig& cmc_cfg,
    float det_conf,
    float det_iou,
    int max_det,
    bool async_cmc,
    bool save_video,
    double out_fps,
    SequenceTimingStats& stats) {
    FrameSource source;
    if (!source.open(input_path)) {
        std::cerr << "Failed opening sequence source: " << input_path.string() << "\n";
        return false;
    }

    stats.name = seq_name;
    const fs::path txt_path = output_dir / (seq_name + ".txt");
    std::ofstream ofs(txt_path);
    if (!ofs.is_open()) {
        std::cerr << "Failed opening output txt: " << txt_path.string() << "\n";
        return false;
    }
    ofs << std::fixed << std::setprecision(2);

    visdrone::trt::SparseOptFlowCMC cmc(cmc_cfg);
    visdrone::trt::ByteTracker tracker(tracker_cfg);
    cmc.reset();
    tracker.reset();

    cv::VideoWriter writer;
    bool writer_open = false;
    const fs::path mp4_path = output_dir / (seq_name + "_tracked.mp4");

    cv::Mat frame;
    int frame_id = 0;
    while (source.next_frame(frame)) {
        ++frame_id;
        const auto t_frame_0 = std::chrono::steady_clock::now();
        visdrone::trt::FrameTiming det_timing;
        visdrone::trt::CmcResult cmc_res;
        std::vector<visdrone::trt::Detection> dets;

        if (cmc_cfg.enabled && async_cmc) {
            auto cmc_future = std::async(std::launch::async, [&]() {
                return cmc.estimate_using_prev_mask(frame);
            });
            dets = engine.infer(frame, det_conf, det_iou, max_det, &det_timing);
            cmc_res = cmc_future.get();
            cmc.set_last_detections(dets);
        } else {
            dets = engine.infer(frame, det_conf, det_iou, max_det, &det_timing);
            if (cmc_cfg.enabled) {
                cmc_res = cmc.estimate(frame, dets);
            }
        }

        if (cmc_cfg.enabled && cmc_res.valid) {
            ++stats.cmc_valid_frames;
        }

        const auto t_track_0 = std::chrono::steady_clock::now();
        const cv::Matx23f* warp_ptr =
            (cmc_cfg.enabled && cmc_res.valid) ? &cmc_res.warp : nullptr;
        const std::vector<visdrone::trt::Track> tracks =
            tracker.update(dets, warp_ptr, frame.cols, frame.rows);
        const auto t_frame_1 = std::chrono::steady_clock::now();
        const double track_ms =
            std::chrono::duration<double, std::milli>(t_frame_1 - t_track_0).count();
        const double wall_ms =
            std::chrono::duration<double, std::milli>(t_frame_1 - t_frame_0).count();

        for (const auto& tr : tracks) {
            const float w = std::max(0.0f, tr.x2 - tr.x1);
            const float h = std::max(0.0f, tr.y2 - tr.y1);
            const int vis_cat = tr.class_id + 1;
            ofs << frame_id << "," << tr.track_id << "," << tr.x1 << "," << tr.y1 << "," << w
                << "," << h << "," << std::setprecision(4) << tr.score << std::setprecision(2)
                << "," << vis_cat << ",-1,-1\n";
            ++stats.total_tracks_emitted;
        }

        if (save_video) {
            if (!writer_open) {
                const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
                writer_open = writer.open(mp4_path.string(), fourcc, out_fps, frame.size());
            }
            if (writer_open) {
                cv::Mat vis = frame.clone();
                draw_tracks(vis, tracks);
                writer.write(vis);
            }
        }

        stats.pre_ms.push_back(det_timing.preprocess_ms);
        stats.infer_ms.push_back(det_timing.inference_ms);
        stats.post_ms.push_back(det_timing.postprocess_ms);
        stats.cmc_ms.push_back(cmc_res.elapsed_ms);
        stats.track_ms.push_back(track_ms);
        stats.total_ms.push_back(wall_ms);
        ++stats.num_frames;
    }

    return stats.num_frames > 0;
}

double vec_mean(const std::vector<double>& v) {
    if (v.empty()) {
        return 0.0;
    }
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

void print_usage() {
    std::cout
        << "Usage: visdrone_track_cli --engine <path> --input <path> --output-dir <path> [options]\n"
        << "  --engine <path>          TensorRT .engine path (required)\n"
        << "  --precision <p>          fp32 | fp16 | int8 (default: fp16)\n"
        << "  --input <path>           Image folder, video file, or root dir with --batch-sequences\n"
        << "  --batch-sequences        Process each subdirectory inside --input as a sequence\n"
        << "  --output-dir <path>      Directory for VisDrone-MOT .txt & timing_summary.json\n"
        << "  --cmc <on|off>           Enable sparse optical-flow CMC (default: on)\n"
        << "  --cmc-max-width <int>    Max CMC optical-flow frame width in px (default: 640)\n"
        << "  --async-cmc <on|off>     Overlap CMC on CPU thread with GPU infer (default: on)\n"
        << "  --high-conf <float>      ByteTrack high threshold (default: 0.50)\n"
        << "  --low-conf <float>       ByteTrack low threshold (default: 0.10)\n"
        << "  --match-iou <float>      Stage-1 IoU threshold (default: 0.30)\n"
        << "  --second-match-iou <f>   Stage-2 low-conf IoU threshold (default: 0.50)\n"
        << "  --max-age <int>          Lost frames before pruning track (default: 30)\n"
        << "  --min-hits <int>         Min hits to confirm new tracks (default: 3)\n"
        << "  --det-conf <float>       Detector floor threshold >= 0.01 (default: 0.05)\n"
        << "  --det-iou <float>        Detector NMS IoU threshold (default: 0.70)\n"
        << "  --max-det <int>          Max detections per frame (default: 500)\n"
        << "  --warmup <int>           GPU warmup iterations before timing (default: 10)\n"
        << "  --save-video             Render annotated <sequence>_tracked.mp4\n"
        << "  --fps <double>           Output MP4 FPS (default: 25.0)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string engine_path;
    std::string precision_str = "fp16";
    std::string input_path;
    std::string output_dir;
    bool batch_sequences = false;
    bool async_cmc = true;
    bool save_video = false;
    double out_fps = 25.0;
    int warmup_iters = 10;
    float det_conf = 0.05f;
    float det_iou = 0.70f;
    int max_det = 500;

    visdrone::trt::TrackerConfig tracker_cfg;
    visdrone::trt::CmcConfig cmc_cfg;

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
        } else if (arg == "--precision") {
            precision_str = need_val(arg);
        } else if (arg == "--input") {
            input_path = need_val(arg);
        } else if (arg == "--batch-sequences") {
            batch_sequences = true;
        } else if (arg == "--output-dir") {
            output_dir = need_val(arg);
        } else if (arg == "--cmc") {
            const std::string v = lower_str(need_val(arg));
            if (v == "on" || v == "true" || v == "1") {
                cmc_cfg.enabled = true;
            } else if (v == "off" || v == "false" || v == "0") {
                cmc_cfg.enabled = false;
            } else {
                std::cerr << "Invalid --cmc value: " << v << " (expected on|off)\n";
                return 2;
            }
        } else if (arg == "--cmc-max-width") {
            cmc_cfg.max_width = std::stoi(need_val(arg));
        } else if (arg == "--async-cmc") {
            const std::string v = lower_str(need_val(arg));
            if (v == "on" || v == "true" || v == "1") {
                async_cmc = true;
            } else if (v == "off" || v == "false" || v == "0") {
                async_cmc = false;
            } else {
                std::cerr << "Invalid --async-cmc value: " << v << " (expected on|off)\n";
                return 2;
            }
        } else if (arg == "--high-conf") {
            tracker_cfg.high_conf = std::stof(need_val(arg));
        } else if (arg == "--low-conf") {
            tracker_cfg.low_conf = std::stof(need_val(arg));
        } else if (arg == "--match-iou") {
            tracker_cfg.match_iou = std::stof(need_val(arg));
        } else if (arg == "--second-match-iou") {
            tracker_cfg.second_match_iou = std::stof(need_val(arg));
        } else if (arg == "--max-age") {
            tracker_cfg.max_age = std::stoi(need_val(arg));
        } else if (arg == "--min-hits") {
            tracker_cfg.min_hits = std::stoi(need_val(arg));
        } else if (arg == "--det-conf") {
            det_conf = std::stof(need_val(arg));
        } else if (arg == "--det-iou") {
            det_iou = std::stof(need_val(arg));
        } else if (arg == "--max-det") {
            max_det = std::stoi(need_val(arg));
        } else if (arg == "--warmup") {
            warmup_iters = std::stoi(need_val(arg));
        } else if (arg == "--save-video") {
            save_video = true;
        } else if (arg == "--fps") {
            out_fps = std::stod(need_val(arg));
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (engine_path.empty() || input_path.empty() || output_dir.empty()) {
        print_usage();
        return 2;
    }

    visdrone::trt::TrtEngine engine;
    if (!engine.load_engine(engine_path, visdrone::trt::parse_precision(precision_str))) {
        return 1;
    }

    const fs::path in_root(input_path);
    const fs::path out_root(output_dir);
    fs::create_directories(out_root);

    std::vector<std::pair<std::string, fs::path>> jobs;
    if (batch_sequences) {
        if (!fs::is_directory(in_root)) {
            std::cerr << "--batch-sequences requires --input to be a directory.\n";
            return 2;
        }
        for (const auto& entry : fs::directory_iterator(in_root)) {
            if (entry.is_directory()) {
                jobs.emplace_back(entry.path().filename().string(), entry.path());
            }
        }
        std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
    } else {
        const std::string name =
            in_root.has_stem() ? in_root.stem().string() : in_root.filename().string();
        jobs.emplace_back(name, in_root);
    }

    if (jobs.empty()) {
        std::cerr << "No sequence inputs found at: " << input_path << "\n";
        return 1;
    }

    // GPU warmup on the first readable frame so kernel compilation isn't counted in latency.
    if (warmup_iters > 0) {
        FrameSource warmup_src;
        if (warmup_src.open(jobs[0].second)) {
            cv::Mat first_frame;
            if (warmup_src.next_frame(first_frame)) {
                for (int w = 0; w < warmup_iters; ++w) {
                    (void)engine.infer(first_frame, det_conf, det_iou, max_det, nullptr);
                }
            }
        }
    }

    std::vector<SequenceTimingStats> all_stats;
    std::vector<double> agg_pre, agg_infer, agg_post, agg_cmc, agg_track, agg_total;

    for (const auto& job : jobs) {
        SequenceTimingStats seq_stats;
        if (!run_sequence(
                job.first,
                job.second,
                out_root,
                engine,
                tracker_cfg,
                cmc_cfg,
                det_conf,
                det_iou,
                max_det,
                async_cmc,
                save_video,
                out_fps,
                seq_stats)) {
            return 1;
        }
        std::cout << "Tracked " << job.first << " (" << seq_stats.num_frames << " frames, "
                  << seq_stats.total_tracks_emitted << " boxes): mean="
                  << std::fixed << std::setprecision(2) << vec_mean(seq_stats.total_ms)
                  << " ms (pre=" << vec_mean(seq_stats.pre_ms)
                  << ", infer=" << vec_mean(seq_stats.infer_ms)
                  << ", post=" << vec_mean(seq_stats.post_ms)
                  << ", cmc=" << vec_mean(seq_stats.cmc_ms)
                  << ", track=" << vec_mean(seq_stats.track_ms) << ")\n";

        agg_pre.insert(agg_pre.end(), seq_stats.pre_ms.begin(), seq_stats.pre_ms.end());
        agg_infer.insert(agg_infer.end(), seq_stats.infer_ms.begin(), seq_stats.infer_ms.end());
        agg_post.insert(agg_post.end(), seq_stats.post_ms.begin(), seq_stats.post_ms.end());
        agg_cmc.insert(agg_cmc.end(), seq_stats.cmc_ms.begin(), seq_stats.cmc_ms.end());
        agg_track.insert(agg_track.end(), seq_stats.track_ms.begin(), seq_stats.track_ms.end());
        agg_total.insert(agg_total.end(), seq_stats.total_ms.begin(), seq_stats.total_ms.end());
        all_stats.push_back(std::move(seq_stats));
    }

    std::vector<double> sorted_total = agg_total;
    std::sort(sorted_total.begin(), sorted_total.end());
    const double mean_ms = vec_mean(agg_total);
    const double p50_ms = percentile_sorted(sorted_total, 50.0);
    const double p95_ms = percentile_sorted(sorted_total, 95.0);
    const double fps = (mean_ms > 0.0) ? (1000.0 / mean_ms) : 0.0;

    const fs::path summary_path = out_root / "timing_summary.json";
    std::ofstream jfs(summary_path);
    jfs << std::fixed << std::setprecision(4);
    jfs << "{\n";
    jfs << "  \"engine\": \"" << json_escape(engine_path) << "\",\n";
    jfs << "  \"precision\": \"" << visdrone::trt::precision_to_string(engine.info().precision)
        << "\",\n";
    jfs << "  \"decoder_type\": \""
        << visdrone::trt::decoder_to_string(engine.info().decoder_type) << "\",\n";
    jfs << "  \"gpu_name\": \"" << json_escape(query_gpu_name()) << "\",\n";
    jfs << "  \"cmc_enabled\": " << (cmc_cfg.enabled ? "true" : "false") << ",\n";
    jfs << "  \"async_cmc\": " << ((cmc_cfg.enabled && async_cmc) ? "true" : "false") << ",\n";
    jfs << "  \"num_sequences\": " << all_stats.size() << ",\n";
    jfs << "  \"num_frames\": " << agg_total.size() << ",\n";
    jfs << "  \"warmup_frames\": " << warmup_iters << ",\n";
    jfs << "  \"mean_ms\": " << mean_ms << ",\n";
    jfs << "  \"p50_ms\": " << p50_ms << ",\n";
    jfs << "  \"p95_ms\": " << p95_ms << ",\n";
    jfs << "  \"fps\": " << fps << ",\n";
    jfs << "  \"stage_ms\": {\n";
    jfs << "    \"preprocess_ms\": " << vec_mean(agg_pre) << ",\n";
    jfs << "    \"inference_ms\": " << vec_mean(agg_infer) << ",\n";
    jfs << "    \"postprocess_ms\": " << vec_mean(agg_post) << ",\n";
    jfs << "    \"cmc_ms\": " << vec_mean(agg_cmc) << ",\n";
    jfs << "    \"track_ms\": " << vec_mean(agg_track) << "\n";
    jfs << "  },\n";
    jfs << "  \"sequences\": [\n";
    for (std::size_t i = 0; i < all_stats.size(); ++i) {
        const auto& s = all_stats[i];
        const double seq_mean = vec_mean(s.total_ms);
        jfs << "    {\"name\": \"" << json_escape(s.name) << "\", \"num_frames\": " << s.num_frames
            << ", \"boxes\": " << s.total_tracks_emitted
            << ", \"cmc_valid_frames\": " << s.cmc_valid_frames
            << ", \"mean_ms\": " << seq_mean
            << ", \"cmc_ms\": " << vec_mean(s.cmc_ms)
            << ", \"track_ms\": " << vec_mean(s.track_ms) << "}";
        jfs << (i + 1 < all_stats.size() ? ",\n" : "\n");
    }
    jfs << "  ]\n";
    jfs << "}\n";

    std::cout << "MOT complete (" << all_stats.size() << " sequences, " << agg_total.size()
              << " frames, cmc=" << (cmc_cfg.enabled ? "on" : "off")
              << ", async_cmc=" << ((cmc_cfg.enabled && async_cmc) ? "on" : "off") << "): mean="
              << std::setprecision(2) << mean_ms << " ms | p50=" << p50_ms << " ms | p95="
              << p95_ms << " ms | FPS=" << fps << "\n";
    return 0;
}
