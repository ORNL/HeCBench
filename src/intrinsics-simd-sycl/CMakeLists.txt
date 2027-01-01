# intrinsics-simd-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME intrinsics-simd
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES language
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../intrinsics-simd-cuda
)
