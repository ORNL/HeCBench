# gabor-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME gabor
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES imaging
)
