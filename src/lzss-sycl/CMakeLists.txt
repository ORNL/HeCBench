# lzss-sycl/CMakeLists.txt

FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/lzss/fetch.sh")

add_hecbench_benchmark(
    NAME lzss
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES compression
)
