# gftt-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME gftt
    MODEL hip
    SOURCES main.cu
    CATEGORIES imaging
)
