# gbdt-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME gbdt
    MODEL cuda
    SOURCES main.cu
    CATEGORIES ml
)
