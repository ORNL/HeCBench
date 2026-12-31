# minkowski-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME minkowski
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES math
)
