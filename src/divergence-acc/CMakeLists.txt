# divergence-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME divergence
    MODEL acc
    SOURCES divergence.cpp
    CATEGORIES math
)
