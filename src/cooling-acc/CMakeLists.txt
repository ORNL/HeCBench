# cooling-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME cooling
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES simulation
)
