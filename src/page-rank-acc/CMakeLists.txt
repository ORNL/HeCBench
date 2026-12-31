# page-rank-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME page-rank
    MODEL acc
    SOURCES main.cpp
    CATEGORIES ml
)
