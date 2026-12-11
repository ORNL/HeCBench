# daphne-hip/CMakeLists.txt

# The test data is shared by all backends (src/data/daphne/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/daphne/fetch.sh")

add_hecbench_benchmark(
    NAME daphne
    MODEL hip
    SOURCES
        ${CMAKE_SOURCE_DIR}/src/daphne-cuda/src/common/main.cpp
        src/points2image/kernel.cu
    INCLUDE_DIRS
        ${CMAKE_SOURCE_DIR}/src/daphne-cuda/src/include
        ${CMAKE_SOURCE_DIR}/src/daphne-cuda/src/points2image
    CATEGORIES automotive
)
