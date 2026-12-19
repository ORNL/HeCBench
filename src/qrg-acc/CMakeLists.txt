# qrg-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME qrg
    MODEL acc
    SOURCES main.cpp reference.cpp
    CATEGORIES rng
)
