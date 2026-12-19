# bitonic-sort-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME bitonic-sort
    MODEL acc
    SOURCES main.cpp
    CATEGORIES sorting
)
