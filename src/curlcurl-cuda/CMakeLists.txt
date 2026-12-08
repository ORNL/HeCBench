# curlcurl-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME curlcurl
    MODEL cuda
    SOURCES main.cu
    CATEGORIES simulation
    LINK_LIBRARIES cublas
)
