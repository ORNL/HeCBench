# gjk-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME gjk
    MODEL sycl
    SOURCES main.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../gjk-cuda
    CATEGORIES simulation
    COMPILE_OPTIONS -O3
    TEST_ARGS 65536 35 35 100
    TEST_REGEX "-> PASS"
)
