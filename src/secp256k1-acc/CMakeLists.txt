# secp256k1-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME secp256k1
    MODEL acc
    SOURCES main.cpp
    CATEGORIES math
)
