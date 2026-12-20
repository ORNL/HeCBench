# gftt-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME gftt
    MODEL omp
    SOURCES main.cpp
    CATEGORIES imaging
)
