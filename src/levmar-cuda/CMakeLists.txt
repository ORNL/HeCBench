# levmar-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME levmar
    MODEL cuda
    SOURCES main.cu
    CATEGORIES algorithms
)
