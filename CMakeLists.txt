# Thin wrapper so the documented commands work from the repo root (ADR-002).
cmake_minimum_required(VERSION 3.22)
project(WaferLens LANGUAGES CXX)

# Must be in the top-level file, or `ctest --test-dir build-*` finds no tests.
enable_testing()
add_subdirectory(cpp)
