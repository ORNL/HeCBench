# cc-sycl/CMakeLists.txt

# delaunay_n24.egr (470 MB) is shared by all backends (src/data/cc/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/cc/fetch.sh")

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../mis-cuda")

add_hecbench_benchmark(
    NAME cc
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES graph
    INCLUDE_DIRS ${INC_DIR}
)
