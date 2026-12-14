# bicgstab-cuda/CMakeLists.txt

# The matrix is shared by all backends (src/data/bicgstab/DATA-NOTICE).
UNZIPFILE("${CMAKE_CURRENT_LIST_DIR}/../data/bicgstab/TEM27623.tar.gz")

add_hecbench_benchmark(
    NAME bicgstab
    MODEL cuda
    SOURCES main.cu
    CATEGORIES math
    LINK_LIBRARIES cublas cusparse
)
