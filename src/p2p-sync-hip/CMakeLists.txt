# p2p-sync-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME p2p-sync
    MODEL hip
    SOURCES main.cu
    CATEGORIES bandwidth
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../p2p-sync-cuda
    TEST_ARGS 131072
    TEST_REGEX "(?:LL8,120,)([0-9.]+)"
    TEST_TIMEOUT 120
)
