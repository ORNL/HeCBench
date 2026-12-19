# bonds-acc/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../bonds-sycl")

add_hecbench_benchmark(
    NAME bonds
    MODEL acc
    SOURCES bondsEngine.cpp
    CATEGORIES finance
    INCLUDE_DIRS ${INC_DIR}
)
