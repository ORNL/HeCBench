# chacha20-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME chacha20
    MODEL acc
    SOURCES main.cpp
    CATEGORIES cryptography
)
