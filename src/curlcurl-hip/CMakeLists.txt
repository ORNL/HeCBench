# curlcurl-hip/CMakeLists.txt

add_hecbench_benchmark(
    NAME curlcurl
    MODEL hip
    SOURCES main.cu
    CATEGORIES simulation
    LINK_LIBRARIES hipblas
)
