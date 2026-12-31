# bmf-sycl/CMakeLists.txt

# MNIST.in (9.4 MB) is shared by all backends (src/data/bmf/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/bmf/fetch.sh")

add_hecbench_benchmark(
    NAME bmf
    MODEL sycl
    SOURCES src/main.cpp
    CATEGORIES ml
)
