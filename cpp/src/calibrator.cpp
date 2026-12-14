#include "visdrone_trt/calibrator.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>

#include "visdrone_trt/preprocess.hpp"
#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

namespace fs = std::filesystem;

namespace {

std::string resolve_entry_path(const std::string& raw, const fs::path& base_dir) {
    fs::path p(raw);
    if (p.is_absolute() || fs::exists(p) || base_dir.empty()) {
        return p.string();
    }
    return (base_dir / p).lexically_normal().string();
}

}  // namespace

EntropyCalibrator2::EntropyCalibrator2(
    const std::string& calib_list_path,
    const std::string& calib_cache_path,
    const std::string& project_root,
    int input_size,
    std::size_t max_images)
    : cache_path_(calib_cache_path),
      input_size_(input_size),
      input_elems_(
          3U * static_cast<std::size_t>(input_size) * static_cast<std::size_t>(input_size)) {
    fs::path root_path = project_root.empty() ? fs::path() : fs::path(project_root);
    fs::path list_file = fs::path(resolve_entry_path(calib_list_path, root_path));
    if (!fs::exists(list_file)) {
        throw std::runtime_error("Calibration list not found: " + list_file.string());
    }

    std::ifstream ifs(list_file);
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        image_paths_.push_back(resolve_entry_path(line, root_path));
        if (max_images > 0 && image_paths_.size() >= max_images) {
            break;
        }
    }
    if (image_paths_.empty()) {
        throw std::runtime_error("Calibration list is empty: " + list_file.string());
    }

    host_buffer_.resize(input_elems_);
    const cudaError_t err =
        cudaMalloc(reinterpret_cast<void**>(&device_input_), input_elems_ * sizeof(float));
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaMalloc failed in EntropyCalibrator2: ") + cudaGetErrorString(err));
    }
}

EntropyCalibrator2::~EntropyCalibrator2() {
    if (device_input_ != nullptr) {
        cudaFree(device_input_);
        device_input_ = nullptr;
    }
}

bool EntropyCalibrator2::getBatch(
    void* bindings[],
    const char* names[],
    int nbBindings) noexcept {
    (void)names;
    (void)nbBindings;

    while (current_index_ < image_paths_.size()) {
        const std::string& path = image_paths_[current_index_++];
        cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
        if (bgr.empty()) {
            std::cerr << "[visdrone_trt] Skipping unreadable calibration image: " << path << "\n";
            continue;
        }

        LetterboxMeta meta;
        preprocess_bgr_to_nchw(bgr, input_size_, host_buffer_.data(), &meta);
        const cudaError_t err = cudaMemcpy(
            device_input_,
            host_buffer_.data(),
            input_elems_ * sizeof(float),
            cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            std::cerr << "[visdrone_trt] cudaMemcpy failed in calibrator: "
                      << cudaGetErrorString(err) << "\n";
            return false;
        }
        bindings[0] = device_input_;
        return true;
    }
    return false;
}

const void* EntropyCalibrator2::readCalibrationCache(std::size_t& length) noexcept {
    calib_cache_.clear();
    length = 0;
    if (cache_path_.empty() || !fs::exists(cache_path_)) {
        return nullptr;
    }
    std::ifstream ifs(cache_path_, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return nullptr;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        return nullptr;
    }
    ifs.seekg(0, std::ios::beg);
    calib_cache_.resize(static_cast<std::size_t>(size));
    if (!ifs.read(reinterpret_cast<char*>(calib_cache_.data()), size)) {
        calib_cache_.clear();
        return nullptr;
    }
    length = calib_cache_.size();
    return calib_cache_.data();
}

void EntropyCalibrator2::writeCalibrationCache(const void* cache, std::size_t length) noexcept {
    if (cache_path_.empty() || cache == nullptr || length == 0) {
        return;
    }
    try {
        fs::path out(cache_path_);
        if (out.has_parent_path()) {
            fs::create_directories(out.parent_path());
        }
        std::ofstream ofs(out, std::ios::binary);
        if (ofs.is_open()) {
            ofs.write(reinterpret_cast<const char*>(cache), static_cast<std::streamsize>(length));
        }
    } catch (const std::exception& ex) {
        std::cerr << "[visdrone_trt] Failed writing calibration cache: " << ex.what() << "\n";
    }
}

}  // namespace visdrone::trt
