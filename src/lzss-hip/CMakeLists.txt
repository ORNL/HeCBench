# lzss-hip/CMakeLists.txt

FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/lzss/fetch.sh")

add_hecbench_benchmark(
    NAME lzss
    MODEL hip
    SOURCES main.cu
    CATEGORIES compression
)
