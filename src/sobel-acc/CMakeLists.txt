# sobel-acc/CMakeLists.txt

REQUIREDATAFILE("${CMAKE_CURRENT_LIST_DIR}/../data/sobel/SobelFilter_Input.bmp")

set(SDK_DIR "${CMAKE_CURRENT_LIST_DIR}/../include")

add_hecbench_benchmark(
    NAME sobel
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES imaging
    INCLUDE_DIRS ${SDK_DIR}
)
