#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <NvInfer.h>

namespace visdrone::trt {

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

/// INT8 entropy calibrator reading images from a project-relative calibration list.
class EntropyCalibrator2 final : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    EntropyCalibrator2(
        const std::string& calib_list_path,
        const std::string& calib_cache_path,
        const std::string& project_root,
        int input_size,
        std::size_t max_images = 300);
    ~EntropyCalibrator2() override;

    EntropyCalibrator2(const EntropyCalibrator2&) = delete;
    EntropyCalibrator2& operator=(const EntropyCalibrator2&) = delete;

    int getBatchSize() const noexcept override { return 1; }
    bool getBatch(void* bindings[], const char* names[], int nbBindings) noexcept override;
    const void* readCalibrationCache(std::size_t& length) noexcept override;
    void writeCalibrationCache(const void* cache, std::size_t length) noexcept override;

private:
    std::vector<std::string> image_paths_;
    std::string cache_path_;
    int input_size_ = 1280;
    std::size_t current_index_ = 0;
    std::size_t input_elems_ = 0;
    float* device_input_ = nullptr;
    std::vector<float> host_buffer_;
    std::vector<std::uint8_t> calib_cache_;
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace visdrone::trt
