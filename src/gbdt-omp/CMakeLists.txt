# gbdt-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME gbdt
    MODEL omp
    SOURCES main.cpp
    CATEGORIES ml
)
