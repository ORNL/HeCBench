# distort-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME distort
    MODEL acc
    SOURCES distort.cpp main.cpp
    CATEGORIES imaging
)
