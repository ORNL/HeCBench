# perplexity-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME perplexity
    MODEL acc
    SOURCES main.cpp
    ENABLE_FASTMATH true
    CATEGORIES ml
)
