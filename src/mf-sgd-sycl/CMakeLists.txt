# mf-sgd-sycl/CMakeLists.txt

# ratings.bin, a synthetic rating matrix, is shared by all backends
# (src/data/mf-sgd/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/mf-sgd/fetch.sh")

add_hecbench_benchmark(
    NAME mf-sgd
    MODEL sycl
    SOURCES
        src/main.cpp
        src/sgd.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src
    LINK_LIBRARIES -lpthread
    CATEGORIES ml
)
