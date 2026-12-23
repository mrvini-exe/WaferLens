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
  test_toolchain.cpp)
target_link_libraries(waferlens_tests PRIVATE
  waferlens_core waferlens_warnings GTest::gtest_main)
target_compile_definitions(waferlens_tests PRIVATE
  WAFERLENS_EXPECT_ASAN=$<BOOL:${ENABLE_ASAN}>)
gtest_discover_tests(waferlens_tests)
