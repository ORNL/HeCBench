# nn-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME nn
    MODEL acc
    SOURCES nearestNeighbor.cpp utils.cpp
    CATEGORIES ml
)
