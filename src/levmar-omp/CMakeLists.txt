# levmar-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME levmar
    MODEL omp
    SOURCES main.cpp
    CATEGORIES algorithms
)
