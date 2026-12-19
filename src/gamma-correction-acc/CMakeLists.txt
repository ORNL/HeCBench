# gamma-correction-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME gamma-correction
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
