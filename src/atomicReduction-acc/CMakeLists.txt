# atomicReduction-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME atomicReduction
    MODEL acc
    SOURCES reduction.cpp
    CATEGORIES compression
)
