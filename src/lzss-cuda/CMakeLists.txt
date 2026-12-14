# lzss-cuda/CMakeLists.txt

FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/lzss/fetch.sh")

add_hecbench_benchmark(
    NAME lzss
    MODEL cuda
    SOURCES main.cu
    CATEGORIES compression
)
