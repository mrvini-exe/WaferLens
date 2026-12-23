include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)  # Use extraction time, so a new URL triggers a rebuild.
endif()
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(waferlens_tests
  test_cpu_features.cpp
  test_cpu_model.cpp
  test_gemm.cpp
  test_int8_model.cpp
  test_npy.cpp
  test_ops.cpp
  test_ring_buffer.cpp
  test_stats.cpp
  test_tensor.cpp
  test_toolchain.cpp
  test_wafer.cpp
  test_wlbin.cpp)
target_link_libraries(waferlens_tests PRIVATE
  waferlens_core waferlens_warnings GTest::gtest_main)
target_compile_definitions(waferlens_tests PRIVATE
  WAFERLENS_EXPECT_ASAN=$<BOOL:${ENABLE_ASAN}>
  WAFERLENS_ARTIFACTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../artifacts")
if(WAFERLENS_HAS_ORT)
  target_sources(waferlens_tests PRIVATE test_ort_model.cpp test_pipeline.cpp)
  target_link_libraries(waferlens_tests PRIVATE waferlens_ort)
endif()
gtest_discover_tests(waferlens_tests)
