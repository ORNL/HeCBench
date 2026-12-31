# dmrg-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME dmrg
    MODEL cuda
    SOURCES main.cu
    CATEGORIES math
    LINK_LIBRARIES cublas
)
