# gftt-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME gftt
    MODEL cuda
    SOURCES main.cu
    CATEGORIES imaging
)
