# kclique-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME kclique
    MODEL hip
    SOURCES main.cu
    CATEGORIES graph
)
