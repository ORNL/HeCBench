# convolution1D-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME convolution1D
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
