# rushlarsen-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME rushlarsen
    MODEL acc
    SOURCES main.cpp reference.cpp utils.cpp
    CATEGORIES simulation
)
