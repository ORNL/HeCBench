# sssp-cuda/CMakeLists.txt

# HIP and SYCL share this archive even when the CUDA target is disabled.
UNZIPFILE("${CMAKE_CURRENT_LIST_DIR}/data.tar.gz")

add_hecbench_benchmark(
    NAME sssp
    MODEL cuda
    SOURCES kernel.cu main.cu
    CATEGORIES graph
    LINK_LIBRARIES pthread
    TEST_REGEX "(?m)^PASS$"
)
