# gemvAWQ-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME gemvAWQ
    MODEL hip
    SOURCES main.cu
    CATEGORIES ml
    INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../gemvAWQ-cuda"
)
