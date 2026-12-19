# simplemoc-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME simplemoc
    MODEL acc
    SOURCES init.cpp io.cpp main.cpp
    CATEGORIES simulation
)
