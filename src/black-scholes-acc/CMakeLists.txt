# black-scholes-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME black-scholes
    MODEL acc
    SOURCES blackScholesAnalyticEngine.cpp
    CATEGORIES finance
)
