# gbdt-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME gbdt
    MODEL hip
    SOURCES main.cu
    CATEGORIES ml
)
