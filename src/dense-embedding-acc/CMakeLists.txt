# dense-embedding-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME dense-embedding
    MODEL acc
    SOURCES main.cpp
    CATEGORIES ml
)
