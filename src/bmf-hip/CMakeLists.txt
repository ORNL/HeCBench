# bmf-hip/CMakeLists.txt

# MNIST.in (9.4 MB) is shared by all backends (src/data/bmf/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/bmf/fetch.sh")

add_hecbench_benchmark(
    NAME bmf
    MODEL hip
    SOURCES src/main.cu
    COMPILE_OPTIONS --default-stream=per-thread
    LINK_LIBRARIES -lgomp
    CATEGORIES ml
)
