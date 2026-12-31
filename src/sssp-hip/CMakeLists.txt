# sssp-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME sssp
    MODEL hip
    SOURCES kernel.cu main.cu
    CATEGORIES graph
    LINK_LIBRARIES pthread
    TEST_ARGS -f ../sssp-cuda/input/NYR_input.dat -c ../sssp-cuda/output/NYR_bfs.out
    TEST_REGEX "(?m)^PASS$"
)
