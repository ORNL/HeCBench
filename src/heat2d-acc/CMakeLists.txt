# heat2d-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME heat2d
    MODEL acc
    SOURCES main.cpp
    CATEGORIES simulation
)
