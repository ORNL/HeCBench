# convolution3D-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME convolution3D
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
