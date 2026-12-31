# fwt-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME fwt
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES math
)
