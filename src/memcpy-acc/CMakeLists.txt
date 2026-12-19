# memcpy-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME memcpy
    MODEL acc
    SOURCES main.cpp
    CATEGORIES bandwidth
)
