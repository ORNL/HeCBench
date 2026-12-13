# megakernel-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME megakernel
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES ml
    TEST_ARGS 2 1023 4 10
    TEST_REGEX "(?m)^PASS$"
)
