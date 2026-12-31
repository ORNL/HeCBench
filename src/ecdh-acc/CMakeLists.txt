# ecdh-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME ecdh
    MODEL acc
    SOURCES main.cpp
    CATEGORIES cryptography
)
