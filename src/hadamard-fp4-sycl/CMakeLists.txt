# hadamard-fp4-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME hadamard-fp4
    MODEL sycl
    SOURCES main.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../hadamard-fp4-cuda
    CATEGORIES ml
)
