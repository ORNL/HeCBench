# eigenvalue-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME eigenvalue
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES math
)
