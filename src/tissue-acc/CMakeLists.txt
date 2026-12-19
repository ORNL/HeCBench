# tissue-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME tissue
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES simulation
)
