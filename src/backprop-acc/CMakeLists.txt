# backprop-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME backprop
    MODEL acc
    SOURCES backprop.cpp facetrain.cpp imagenet.cpp main.cpp
    CATEGORIES ml
)
