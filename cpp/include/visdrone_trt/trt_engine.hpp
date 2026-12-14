#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <NvInfer.h>
#include <opencv2/core.hpp>

#include "visdrone_trt/types.hpp"

namespace visdrone::trt {

/// TensorRT 10.x runtime wrapper with pinned host buffers and CUDA event timing.
class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine();

    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    /// Parse ONNX, build a serialized TensorRT engine file for FP32/FP16/INT8, and save it.
    static bool build_engine_from_onnx(
        const std::string& onnx_path,
        const std::string& engine_path,
        const BuildOptions& options);

    /// Load a serialized ``.engine`` plan from disk and allocate pinned I/O buffers.
    bool load_engine(const std::string& engine_path, Precision precision_hint = Precision::kFP16);

    /// Run full single-frame inference (preprocess + GPU enqueueV3 + postprocess).
    std::vector<Detection> infer(
        const cv::Mat& image_bgr,
        float conf_thresh,
        float iou_thresh,
        int max_det,
        FrameTiming* timing = nullptr);

    const EngineInfo& info() const noexcept { return info_; }
    bool is_loaded() const noexcept { return context_ != nullptr; }

private:
    void release() noexcept;

    EngineInfo info_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_end_ = nullptr;

    float* host_input_ = nullptr;
    float* device_input_ = nullptr;
    float* host_output_ = nullptr;
    float* device_output_ = nullptr;
    std::size_t input_elems_ = 0;
    std::size_t output_elems_ = 0;
};

}  // namespace visdrone::trt
