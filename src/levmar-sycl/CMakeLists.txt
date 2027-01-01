# levmar-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME levmar
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES algorithms
)
