# sssp-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME sssp
    MODEL sycl
    SOURCES kernel.cpp main.cpp
    CATEGORIES graph
    LINK_LIBRARIES pthread
    TEST_ARGS -f ../sssp-cuda/input/NYR_input.dat -c ../sssp-cuda/output/NYR_bfs.out
    TEST_REGEX "(?m)^PASS$"
)
