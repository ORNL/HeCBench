# bfs-acc/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../bfs-sycl")

add_hecbench_benchmark(
    NAME bfs
    MODEL acc
    SOURCES bfs.cpp
    CATEGORIES search
    INCLUDE_DIRS ${INC_DIR}
)
