# gaussian-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME gaussian
    MODEL acc
    SOURCES gaussianElim.cpp utils.cpp
    CATEGORIES math
)
