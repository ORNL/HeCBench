# intrinsics-simd-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME intrinsics-simd
    MODEL hip
    SOURCES main.cu
    CATEGORIES language
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../intrinsics-simd-cuda
)
