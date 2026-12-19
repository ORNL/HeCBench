# softmax-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME softmax
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES ml
)
