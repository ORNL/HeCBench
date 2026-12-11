# ge-spmm-hip/CMakeLists.txt

# The graph is shared by all backends (src/data/ge-spmm/DATA-NOTICE).
UNZIPFILE("${CMAKE_CURRENT_LIST_DIR}/../data/ge-spmm/amazon0302.tar.gz")

add_hecbench_benchmark(
    NAME ge-spmm
    MODEL hip
    SOURCES main.cu
    CATEGORIES ml
)
