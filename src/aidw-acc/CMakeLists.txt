# aidw-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME aidw
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES geoscience
)
