# inversek7j-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME inversek7j
    MODEL cuda
    SOURCES main.cu
    CATEGORIES robotics
    COMPILE_OPTIONS -use_fast_math
    TEST_ARGS 256 1024 10
    TEST_REGEX "PASS"
)
