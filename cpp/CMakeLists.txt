cmake_minimum_required(VERSION 3.22)
project(WaferLensCpp VERSION 0.1.0 LANGUAGES CXX)

option(ENABLE_ASAN "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TSAN "Build with ThreadSanitizer (cannot be combined with ENABLE_ASAN)" OFF)
option(WAFERLENS_BUILD_TESTS "Build unit tests" ON)

# Without a build type CMake passes no -O flag at all, which would silently
# invalidate every benchmark.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

# Warnings apply to our targets only, not to third-party code.
add_library(waferlens_warnings INTERFACE)
target_compile_options(waferlens_warnings INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion)

# Sanitizers must reach compile and link steps of everything, including
# GoogleTest: mixing instrumented and plain code gives container-overflow
# false positives.
if(ENABLE_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                      -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()
if(ENABLE_TSAN)
  if(ENABLE_ASAN)
    message(FATAL_ERROR "ENABLE_ASAN and ENABLE_TSAN cannot be combined")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

# No -march=native here: AVX2 code lives in dedicated files with their own flags
# behind a runtime check, so the binary still starts on older CPUs.
add_library(waferlens_core STATIC
  src/conv_fused.cpp
  src/cpu_features.cpp
  src/cpu_model.cpp
  src/gemm.cpp
  src/int8_kernels.cpp
  src/int8_model.cpp
  src/kernels.cpp
  src/npy.cpp
  src/ops.cpp
  src/wafer.cpp
  src/wlbin.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(waferlens_core PRIVATE src/kernels_avx2.cpp src/int8_kernels_avx2.cpp)
  set_source_files_properties(src/kernels_avx2.cpp src/int8_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()
target_include_directories(waferlens_core PUBLIC include)
target_link_libraries(waferlens_core
  PUBLIC OpenMP::OpenMP_CXX Threads::Threads
  PRIVATE waferlens_warnings)

add_executable(runtime_bench bench/runtime_bench.cpp)
target_link_libraries(runtime_bench PRIVATE waferlens_core waferlens_warnings)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  add_executable(roofline_probe bench/roofline_probe.cpp)
  target_link_libraries(roofline_probe PRIVATE waferlens_core waferlens_warnings)
endif()

# ONNX Runtime is a downloaded binary, so the core library builds without it.
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime" CACHE PATH
    "Folder with ONNX Runtime's include/ and lib/")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}/include" PATH_SUFFIXES onnxruntime)
find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib")
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  set(WAFERLENS_HAS_ORT TRUE)
  add_library(onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
  add_library(waferlens_ort STATIC src/ort_model.cpp src/pipeline.cpp)
  target_link_libraries(waferlens_ort
    PUBLIC waferlens_core
    PRIVATE onnxruntime waferlens_warnings)
  add_executable(ort_bench bench/ort_bench.cpp)
  target_link_libraries(ort_bench PRIVATE waferlens_ort waferlens_warnings)
  target_link_libraries(runtime_bench PRIVATE waferlens_ort)
  target_compile_definitions(runtime_bench PRIVATE WAFERLENS_HAS_ORT)
else()
  set(WAFERLENS_HAS_ORT FALSE)
  message(WARNING "ONNX Runtime not found: serving code and its tests are NOT built. "
                  "Run scripts/fetch_onnxruntime.sh first.")
endif()

if(WAFERLENS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
