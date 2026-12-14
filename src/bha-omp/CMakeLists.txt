# bha-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME bha
    MODEL omp
    SOURCES main.cpp
    CATEGORIES robotics
    TEST_ARGS 10000 1000 2 100
    TEST_REGEX "PASS"
)
