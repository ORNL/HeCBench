# asmooth-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME asmooth
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES imaging
)
