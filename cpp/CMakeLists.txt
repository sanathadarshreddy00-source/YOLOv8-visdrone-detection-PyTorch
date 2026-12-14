cmake_minimum_required(VERSION 3.22)
project(visdrone_trt VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

set(TENSORRT_ROOT "" CACHE PATH "Path to TensorRT SDK root containing include/ and lib/")
set(_trt_hints
    "${TENSORRT_ROOT}"
    "$ENV{TENSORRT_ROOT}"
    "$ENV{TRT_ROOT}"
    "C:/TensorRT/TensorRT-10.16.1.11"
    "C:/TensorRT"
)

find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS ${_trt_hints}
    PATH_SUFFIXES include
)
find_library(TENSORRT_INFER_LIB
    NAMES nvinfer_10 nvinfer
    HINTS ${_trt_hints}
    PATH_SUFFIXES lib lib/x64
)
find_library(TENSORRT_ONNX_LIB
    NAMES nvonnxparser_10 nvonnxparser
    HINTS ${_trt_hints}
    PATH_SUFFIXES lib lib/x64
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_INFER_LIB OR NOT TENSORRT_ONNX_LIB)
    message(FATAL_ERROR
        "TensorRT C++ SDK not found. Set -DTENSORRT_ROOT=<path> "
        "(resolved include=${TENSORRT_INCLUDE_DIR}, lib=${TENSORRT_INFER_LIB})."
    )
endif()

get_filename_component(TENSORRT_LIB_DIR "${TENSORRT_INFER_LIB}" DIRECTORY)
get_filename_component(TENSORRT_BIN_DIR "${TENSORRT_INCLUDE_DIR}/../bin" ABSOLUTE)

if(NOT DEFINED OpenCV_DIR OR OpenCV_DIR STREQUAL "")
    if(DEFINED ENV{OpenCV_DIR} AND NOT "$ENV{OpenCV_DIR}" STREQUAL "")
        set(OpenCV_DIR "$ENV{OpenCV_DIR}" CACHE PATH "Path to OpenCVConfig.cmake" FORCE)
    else()
        foreach(_cv_cand "C:/opencv/opencv/build" "C:/opencv/build" "C:/opencv")
            if(EXISTS "${_cv_cand}/OpenCVConfig.cmake")
                set(OpenCV_DIR "${_cv_cand}" CACHE PATH "Path to OpenCVConfig.cmake" FORCE)
                break()
            endif()
        endforeach()
    endif()
endif()

find_package(OpenCV REQUIRED)
get_filename_component(OPENCV_BIN_DIR "${OpenCV_DIR}/x64/vc16/bin" ABSOLUTE)

add_library(visdrone_trt STATIC
    src/preprocess.cpp
    src/postprocess.cpp
    src/calibrator.cpp
    src/trt_engine.cpp
    src/cmc.cpp
    src/kalman_tracker.cpp
)
target_include_directories(visdrone_trt
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${TENSORRT_INCLUDE_DIR}"
        ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(visdrone_trt
    PUBLIC
        CUDA::cudart
        "${TENSORRT_INFER_LIB}"
        "${TENSORRT_ONNX_LIB}"
        ${OpenCV_LIBS}
)
if(MSVC)
    target_compile_definitions(visdrone_trt PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(visdrone_trt PRIVATE /W4 /EHsc)
else()
    target_compile_options(visdrone_trt PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(visdrone_infer_cli apps/visdrone_infer_cli.cpp)
target_link_libraries(visdrone_infer_cli PRIVATE visdrone_trt)

add_executable(visdrone_benchmark_cli apps/visdrone_benchmark_cli.cpp)
target_link_libraries(visdrone_benchmark_cli PRIVATE visdrone_trt)

add_executable(visdrone_track_cli apps/visdrone_track_cli.cpp)
target_link_libraries(visdrone_track_cli PRIVATE visdrone_trt)

enable_testing()
add_executable(visdrone_trt_unit_tests tests/test_visdrone_trt.cpp)
target_link_libraries(visdrone_trt_unit_tests PRIVATE visdrone_trt)
add_test(NAME visdrone_trt_unit_tests COMMAND visdrone_trt_unit_tests)

add_executable(visdrone_mot_unit_tests tests/test_mot_cmc.cpp)
target_link_libraries(visdrone_mot_unit_tests PRIVATE visdrone_trt)
add_test(NAME visdrone_mot_unit_tests COMMAND visdrone_mot_unit_tests)

if(WIN32)
    set_tests_properties(visdrone_trt_unit_tests visdrone_mot_unit_tests PROPERTIES
        ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:${TENSORRT_BIN_DIR};PATH=path_list_prepend:${TENSORRT_LIB_DIR};PATH=path_list_prepend:${OPENCV_BIN_DIR};PATH=path_list_prepend:${CUDAToolkit_BIN_DIR}"
    )
endif()
