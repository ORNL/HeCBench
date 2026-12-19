# memtest-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME memtest
    MODEL acc
    SOURCES main.cpp
    CATEGORIES bandwidth
)
