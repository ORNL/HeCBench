# dp-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME dp
    MODEL acc
    SOURCES main.cpp shrUtils.cpp
    CATEGORIES math
)
