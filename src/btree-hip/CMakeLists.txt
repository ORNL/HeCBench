# btree-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME btree
    MODEL hip
    SOURCES main.cu
    CATEGORIES search
)
