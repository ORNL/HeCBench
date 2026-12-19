# atomicIntrinsics-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME atomicIntrinsics
    MODEL acc
    SOURCES main.cpp
    CATEGORIES compression
)
