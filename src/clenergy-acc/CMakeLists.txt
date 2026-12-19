# clenergy-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME clenergy
    MODEL acc
    SOURCES WKFUtils.cpp clenergy.cpp
    CATEGORIES simulation
)
