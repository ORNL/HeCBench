# popcount-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME popcount
    MODEL acc
    SOURCES main.cpp
    CATEGORIES language
)
