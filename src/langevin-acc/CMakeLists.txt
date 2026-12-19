# langevin-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME langevin
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES math
)
