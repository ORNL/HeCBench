# mdh-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME mdh
    MODEL acc
    SOURCES WKFUtils.cpp main.cpp
    CATEGORIES simulation
)
