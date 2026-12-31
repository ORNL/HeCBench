# background-subtract-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME background-subtract
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
