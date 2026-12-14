#include "visdrone_trt/trt_engine.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

#include <NvOnnxParser.h>

#include "visdrone_trt/calibrator.hpp"
#include "visdrone_trt/postprocess.hpp"
#include "visdrone_trt/preprocess.hpp"

namespace visdrone::trt {

namespace fs = std::filesystem;

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << msg << "\n";
        }
    }
};

TrtLogger& global_logger() {
    static TrtLogger logger;
    return logger;
}

std::size_t volume(const nvinfer1::Dims& dims) {
    std::size_t total = 1U;
    for (int i = 0; i < dims.nbDims; ++i) {
        total *= static_cast<std::size_t>(dims.d[i]);
    }
    return total;
}

void check_cuda(cudaError_t err, const char* context_msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string(context_msg) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

TrtEngine::~TrtEngine() {
    release();
}

void TrtEngine::release() noexcept {
    if (host_input_ != nullptr) {
        cudaFreeHost(host_input_);
        host_input_ = nullptr;
    }
    if (host_output_ != nullptr) {
        cudaFreeHost(host_output_);
        host_output_ = nullptr;
    }
    if (device_input_ != nullptr) {
        cudaFree(device_input_);
        device_input_ = nullptr;
    }
    if (device_output_ != nullptr) {
        cudaFree(device_output_);
        device_output_ = nullptr;
    }
    if (ev_start_ != nullptr) {
        cudaEventDestroy(ev_start_);
        ev_start_ = nullptr;
    }
    if (ev_end_ != nullptr) {
        cudaEventDestroy(ev_end_);
        ev_end_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    context_.reset();
    engine_.reset();
    runtime_.reset();
}

bool TrtEngine::build_engine_from_onnx(
    const std::string& onnx_path,
    const std::string& engine_path,
    const BuildOptions& options) {
    if (!fs::exists(onnx_path)) {
        std::cerr << "[visdrone_trt] ONNX file not found: " << onnx_path << "\n";
        return false;
    }

    auto builder = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(global_logger()));
    if (!builder) {
        return false;
    }

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0U));
    if (!network) {
        return false;
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, global_logger()));
    if (!parser) {
        return false;
    }

    if (!parser->parseFromFile(
            onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "[visdrone_trt] Failed to parse ONNX graph: " << onnx_path << "\n";
        return false;
    }

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        return false;
    }

    config->setMemoryPoolLimit(
        nvinfer1::MemoryPoolType::kWORKSPACE,
        options.workspace_mb * (1ULL << 20));

    std::unique_ptr<EntropyCalibrator2> calibrator;
    if (options.precision == Precision::kFP16) {
        if (builder->platformHasFastFp16()) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
    } else if (options.precision == Precision::kINT8) {
        if (builder->platformHasFastFp16()) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
        if (options.calib_list_path.empty()) {
            std::cerr << "[visdrone_trt] INT8 precision requires calib_list_path.\n";
            return false;
        }
        calibrator = std::make_unique<EntropyCalibrator2>(
            options.calib_list_path,
            options.calib_cache_path,
            options.project_root,
            options.input_size);
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        config->setInt8Calibrator(calibrator.get());
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    }

    std::cout << "[visdrone_trt] Building TensorRT " << precision_to_string(options.precision)
              << " engine from " << onnx_path << "...\n";
    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::cerr << "[visdrone_trt] buildSerializedNetwork failed.\n";
        return false;
    }

    fs::path out_path(engine_path);
    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path());
    }
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs.is_open()) {
        std::cerr << "[visdrone_trt] Failed to open engine output file: " << engine_path << "\n";
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    std::cout << "[visdrone_trt] Saved engine (" << (plan->size() / 1e6) << " MB): "
              << engine_path << "\n";
    return ofs.good();
}

bool TrtEngine::load_engine(const std::string& engine_path, Precision precision_hint) {
    release();
    if (!fs::exists(engine_path)) {
        std::cerr << "[visdrone_trt] Engine file not found: " << engine_path << "\n";
        return false;
    }

    std::ifstream ifs(engine_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!ifs.read(bytes.data(), size)) {
        return false;
    }

    runtime_.reset(nvinfer1::createInferRuntime(global_logger()));
    if (!runtime_) {
        return false;
    }
    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine_) {
        return false;
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        return false;
    }

    info_ = EngineInfo{};
    info_.engine_path = engine_path;
    info_.precision = precision_hint;

    const int nb_tensors = engine_->getNbIOTensors();
    for (int i = 0; i < nb_tensors; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const auto mode = engine_->getTensorIOMode(name);
        const nvinfer1::Dims dims = engine_->getTensorShape(name);
        std::vector<int64_t> shape;
        shape.reserve(static_cast<std::size_t>(dims.nbDims));
        for (int d = 0; d < dims.nbDims; ++d) {
            shape.push_back(static_cast<int64_t>(dims.d[d]));
        }

        if (mode == nvinfer1::TensorIOMode::kINPUT && info_.input_name.empty()) {
            info_.input_name = name;
            info_.input_shape = shape;
            input_elems_ = volume(dims);
            if (shape.size() == 4 && shape[2] > 0) {
                info_.input_size = static_cast<int>(shape[2]);
            }
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && info_.output_name.empty()) {
            info_.output_name = name;
            info_.output_shape = shape;
            output_elems_ = volume(dims);
            info_.decoder_type = infer_decoder_type(shape);
        }
    }

    if (info_.input_name.empty() || info_.output_name.empty() ||
        info_.decoder_type == DecoderType::kUnknown) {
        std::cerr << "[visdrone_trt] Invalid or unsupported engine I/O tensor metadata.\n";
        release();
        return false;
    }

    check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    check_cuda(cudaEventCreate(&ev_start_), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&ev_end_), "cudaEventCreate(end)");
    check_cuda(
        cudaMallocHost(reinterpret_cast<void**>(&host_input_), input_elems_ * sizeof(float)),
        "cudaMallocHost(input)");
    check_cuda(
        cudaMallocHost(reinterpret_cast<void**>(&host_output_), output_elems_ * sizeof(float)),
        "cudaMallocHost(output)");
    check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device_input_), input_elems_ * sizeof(float)),
        "cudaMalloc(input)");
    check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device_output_), output_elems_ * sizeof(float)),
        "cudaMalloc(output)");

    if (!context_->setTensorAddress(info_.input_name.c_str(), device_input_) ||
        !context_->setTensorAddress(info_.output_name.c_str(), device_output_)) {
        std::cerr << "[visdrone_trt] Failed to bind TensorRT tensor addresses.\n";
        release();
        return false;
    }
    return true;
}

std::vector<Detection> TrtEngine::infer(
    const cv::Mat& image_bgr,
    float conf_thresh,
    float iou_thresh,
    int max_det,
    FrameTiming* timing) {
    if (!is_loaded()) {
        throw std::runtime_error("TrtEngine::infer called before loading an engine.");
    }

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    LetterboxMeta meta;
    preprocess_bgr_to_nchw(image_bgr, info_.input_size, host_input_, &meta);
    const auto t1 = Clock::now();

    check_cuda(
        cudaMemcpyAsync(
            device_input_,
            host_input_,
            input_elems_ * sizeof(float),
            cudaMemcpyHostToDevice,
            stream_),
        "cudaMemcpyAsync H2D");
    check_cuda(cudaEventRecord(ev_start_, stream_), "cudaEventRecord(start)");
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("TensorRT enqueueV3 failed.");
    }
    check_cuda(cudaEventRecord(ev_end_, stream_), "cudaEventRecord(end)");
    check_cuda(
        cudaMemcpyAsync(
            host_output_,
            device_output_,
            output_elems_ * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream_),
        "cudaMemcpyAsync D2H");
    check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    const auto t2 = Clock::now();

    std::vector<Detection> detections = decode_output(
        host_output_,
        info_.output_shape,
        info_.decoder_type,
        meta,
        conf_thresh,
        iou_thresh,
        max_det);
    const auto t3 = Clock::now();

    if (timing != nullptr) {
        timing->preprocess_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->inference_ms =
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing->postprocess_ms =
            std::chrono::duration<double, std::milli>(t3 - t2).count();
        timing->total_ms =
            std::chrono::duration<double, std::milli>(t3 - t0).count();
    }
    return detections;
}

}  // namespace visdrone::trt
