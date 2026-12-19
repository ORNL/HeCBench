# hwt1d-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME hwt1d
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES simulation
)
