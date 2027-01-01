# levmar-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME levmar
    MODEL hip
    SOURCES main.cu
    CATEGORIES algorithms
)
