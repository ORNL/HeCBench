# gjk-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME gjk
    MODEL cuda
    SOURCES main.cu
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    CATEGORIES simulation
    COMPILE_OPTIONS -O3
    TEST_ARGS 65536 35 35 100
    TEST_REGEX "-> PASS"
)
