# compute-score-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME compute-score
    MODEL acc
    SOURCES main.cpp options.cpp
    CATEGORIES compression
)
