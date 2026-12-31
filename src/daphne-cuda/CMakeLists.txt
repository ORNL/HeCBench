# daphne-cuda/CMakeLists.txt

# The test data is shared by all backends (src/data/daphne/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/daphne/fetch.sh")

add_hecbench_benchmark(
    NAME daphne
    MODEL cuda
    SOURCES
        src/common/main.cpp
        src/points2image/kernel.cu
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    CATEGORIES automotive
)
