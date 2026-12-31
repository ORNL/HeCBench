# stddev-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME stddev
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES ml
)
