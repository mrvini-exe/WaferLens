cmake_minimum_required(VERSION 3.22)
project(WaferLensCpp VERSION 0.1.0 LANGUAGES CXX)

option(ENABLE_ASAN "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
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

# No -march=native here: AVX2 code will live in dedicated files with their own
# flags behind a runtime check, so the binary still starts on older CPUs.
add_library(waferlens_core STATIC
  src/cpu_features.cpp
  src/npy.cpp
  src/wlbin.cpp)
target_include_directories(waferlens_core PUBLIC include)
target_link_libraries(waferlens_core
  PUBLIC OpenMP::OpenMP_CXX Threads::Threads
  PRIVATE waferlens_warnings)

if(WAFERLENS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
