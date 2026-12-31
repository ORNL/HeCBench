# bezier-surface-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME bezier-surface
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
