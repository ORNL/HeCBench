# aobench-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME aobench
    MODEL acc
    SOURCES ao.cpp
    ENABLE_FASTMATH true
    CATEGORIES imaging
)
