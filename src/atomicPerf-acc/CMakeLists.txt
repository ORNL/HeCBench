# atomicPerf-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME atomicPerf
    MODEL acc
    SOURCES main.cpp
    CATEGORIES compression
)
