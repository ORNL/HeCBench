# minibude-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME minibude
    MODEL acc
    SOURCES kernel.cpp main.cpp
    CATEGORIES bioinformatics
)
