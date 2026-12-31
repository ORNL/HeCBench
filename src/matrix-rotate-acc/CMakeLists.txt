# matrix-rotate-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME matrix-rotate
    MODEL acc
    SOURCES main.cpp
    CATEGORIES math
)
