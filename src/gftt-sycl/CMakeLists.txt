# gftt-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME gftt
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES imaging
)
