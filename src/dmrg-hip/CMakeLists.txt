# dmrg-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME dmrg
    MODEL hip
    SOURCES main.cu
    CATEGORIES math
    LINK_LIBRARIES hipblas
)
