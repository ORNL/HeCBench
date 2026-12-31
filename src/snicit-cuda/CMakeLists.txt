# snicit-cuda/CMakeLists.txt

FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/dataset/beyond/CIFAR-10/fetch.sh")

add_hecbench_benchmark(
    NAME snicit
    MODEL cuda
    SOURCES src/beyond.cu
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/3rd-party
    COMPILE_OPTIONS --extended-lambda
    CATEGORIES ml
)
