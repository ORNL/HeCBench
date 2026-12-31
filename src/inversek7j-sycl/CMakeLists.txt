# inversek7j-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME inversek7j
    MODEL sycl
    SOURCES main.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../inversek7j-cuda
    CATEGORIES robotics
    COMPILE_OPTIONS -ffast-math -fno-approx-func
    TEST_ARGS 256 1024 10
    TEST_REGEX "PASS"
)
