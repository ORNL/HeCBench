# grrt-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME grrt
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES simulation
)
