# b+tree-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME b+tree
    MODEL acc
    SOURCES main.c
            kernel/kernel_wrapper.c
            kernel/kernel2_wrapper.c
            util/num/num.c
            util/timer/timer.c
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/util/num
                 ${CMAKE_CURRENT_SOURCE_DIR}/kernel
                 ${CMAKE_CURRENT_SOURCE_DIR}/util/timer
    CATEGORIES search
    LINK_LIBRARIES m
    C_AS_CXX
)
