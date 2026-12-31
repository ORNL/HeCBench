# gd-cuda/CMakeLists.txt

# gisette_scale (254 MB) is shared by gd and kmc (src/data/libsvm/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/libsvm/fetch.sh")

add_hecbench_benchmark(
    NAME gd
    MODEL cuda
    SOURCES main.cu utils.cpp
    CATEGORIES ml
)
