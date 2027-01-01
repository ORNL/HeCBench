# gbdt-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME gbdt
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES ml
)
