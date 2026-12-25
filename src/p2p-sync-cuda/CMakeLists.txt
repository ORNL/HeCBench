# p2p-sync-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME p2p-sync
    MODEL cuda
    SOURCES main.cu
    CATEGORIES bandwidth
    TEST_ARGS 131072
    TEST_REGEX "(?:LL8,120,)([0-9.]+)"
    TEST_TIMEOUT 120
)
