# kclique-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME kclique
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES graph
)
