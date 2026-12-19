# ising-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME ising
    MODEL acc
    SOURCES main.cpp
    CATEGORIES simulation
)
