# haversine-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME haversine
    MODEL acc
    SOURCES main.cpp distance.cpp
    ENABLE_FASTMATH true
    CATEGORIES geoscience
)
