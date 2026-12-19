# kalman-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME kalman
    MODEL acc
    SOURCES main.cpp
    CATEGORIES ml
)
