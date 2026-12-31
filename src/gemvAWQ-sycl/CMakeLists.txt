# gemvAWQ-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME gemvAWQ
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES ml
    INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../include" "${CMAKE_CURRENT_LIST_DIR}/../gemvAWQ-cuda"
    COMPILE_OPTIONS -DUSE_EVENTLESS_ENQUEUE
)
