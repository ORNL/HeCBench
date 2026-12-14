# hadamard-fp4-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME hadamard-fp4
    MODEL cuda
    SOURCES main.cu
    CATEGORIES ml
)
