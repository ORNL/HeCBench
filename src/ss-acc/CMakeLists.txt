# ss-acc/CMakeLists.txt

REQUIREDATAFILE("${CMAKE_CURRENT_LIST_DIR}/../data/ss/StringSearch_Input.txt")

add_hecbench_benchmark(
    NAME ss
    MODEL acc
    SOURCES main.cpp
    CATEGORIES search
)
