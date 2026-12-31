# gemvAWQ-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME gemvAWQ
    MODEL cuda
    SOURCES main.cu
    CATEGORIES ml
)
