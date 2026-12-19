# svd3x3-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME svd3x3
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES math
)
