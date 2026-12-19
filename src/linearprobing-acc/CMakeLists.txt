# linearprobing-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME linearprobing
    MODEL acc
    SOURCES linearprobing.cpp main.cpp test.cpp
    CATEGORIES search
)
# std::atomic_ref (C++20) is used in the kernels
if(TARGET linearprobing-acc)
    set_target_properties(linearprobing-acc PROPERTIES CXX_STANDARD 20)
endif()
