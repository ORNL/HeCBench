# contract-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME contract
    MODEL acc
    SOURCES main.cpp
    CATEGORIES compression
)
