# henry-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME henry
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES simulation
)
