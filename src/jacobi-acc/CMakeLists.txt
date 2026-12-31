# jacobi-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME jacobi
    MODEL acc
    SOURCES main.cpp
    CATEGORIES math
)
