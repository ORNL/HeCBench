# stencil1d-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME stencil1d
    MODEL acc
    SOURCES stencil_1d.cpp
    CATEGORIES imaging
)
