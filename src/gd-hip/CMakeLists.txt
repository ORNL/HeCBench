# gd-hip/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../gd-cuda")

# gisette_scale (254 MB) is shared by gd and kmc (src/data/libsvm/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/libsvm/fetch.sh")

add_hecbench_benchmark(
    NAME gd
    MODEL hip
    SOURCES main.cu ${INC_DIR}/utils.cpp
    COMPILE_OPTIONS -munsafe-fp-atomics
    CATEGORIES ml
)
