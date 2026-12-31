# snicit-sycl/CMakeLists.txt

FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../snicit-cuda/dataset/beyond/CIFAR-10/fetch.sh")

add_hecbench_benchmark(
    NAME snicit
    MODEL sycl
    SOURCES src/beyond.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../snicit-cuda/3rd-party
    CATEGORIES ml
)
