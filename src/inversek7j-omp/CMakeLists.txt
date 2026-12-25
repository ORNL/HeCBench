# inversek7j-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME inversek7j
    MODEL omp
    SOURCES main.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../inversek7j-cuda
    CATEGORIES robotics
    ENABLE_FASTMATH true
    TEST_ARGS 256 1024 10
    TEST_REGEX "PASS"
)
