#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace visdrone::trt {

enum class Precision {
    kFP32,
    kFP16,
    kINT8,
};

enum class DecoderType {
    kYoloEnd2End,
    kYoloRawNms,
    kUnknown,
};

struct LetterboxMeta {
    float ratio = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int orig_w = 0;
    int orig_h = 0;
    int target_size = 1280;
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = -1;
};

struct FrameTiming {
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

struct BuildOptions {
    Precision precision = Precision::kFP16;
    std::size_t workspace_mb = 2048;
    std::string calib_list_path;
    std::string calib_cache_path;
    std::string project_root;
    int input_size = 1280;
};

struct EngineInfo {
    std::string engine_path;
    std::string input_name;
    std::string output_name;
    std::vector<int64_t> input_shape;
    std::vector<int64_t> output_shape;
    DecoderType decoder_type = DecoderType::kUnknown;
    int input_size = 1280;
    Precision precision = Precision::kFP32;
};

inline std::string precision_to_string(Precision precision) {
    switch (precision) {
        case Precision::kFP32:
            return "fp32";
        case Precision::kFP16:
            return "fp16";
        case Precision::kINT8:
            return "int8";
    }
    return "fp32";
}

inline Precision parse_precision(const std::string& raw) {
    if (raw == "fp32" || raw == "FP32") {
        return Precision::kFP32;
    }
    if (raw == "fp16" || raw == "FP16") {
        return Precision::kFP16;
    }
    if (raw == "int8" || raw == "INT8") {
        return Precision::kINT8;
    }
    return Precision::kFP16;
}

inline std::string decoder_to_string(DecoderType decoder) {
    switch (decoder) {
        case DecoderType::kYoloEnd2End:
            return "yolo_end2end";
        case DecoderType::kYoloRawNms:
            return "yolo_raw_nms";
        case DecoderType::kUnknown:
            return "unknown";
    }
    return "unknown";
}

}  // namespace visdrone::trt
