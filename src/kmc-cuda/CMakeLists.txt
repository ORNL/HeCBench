# kmc-cuda/CMakeLists.txt

# gisette_scale (254 MB) is shared by gd and kmc (src/data/libsvm/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/libsvm/fetch.sh")

add_hecbench_benchmark(
    NAME kmc
    MODEL cuda
    SOURCES main.cu svm.cpp
    CATEGORIES ml
    LINK_LIBRARIES cublas
)
