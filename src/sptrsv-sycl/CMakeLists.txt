# sptrsv-sycl/CMakeLists.txt

# lp1.mtx is shared by all backends.
UNZIPFILE("${CMAKE_CURRENT_LIST_DIR}/lp1.mtx.tgz")

add_hecbench_benchmark(
    NAME sptrsv
    MODEL sycl
    SOURCES main.cpp sptrsv_syncfree.cpp
    CATEGORIES math
    COMPILE_OPTIONS -DWARP_PER_BLOCK=8 -DVALUE_TYPE=double -DBENCH_REPEAT=100 
)
