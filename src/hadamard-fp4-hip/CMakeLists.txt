# hadamard-fp4-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME hadamard-fp4
    MODEL hip
    SOURCES main.cu
    INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../hadamard-fp4-cuda
    CATEGORIES ml
)
