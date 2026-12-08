# kclique-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME kclique
    MODEL cuda
    SOURCES main.cu
    CATEGORIES graph
)
