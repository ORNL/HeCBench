# mandelbrot-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME mandelbrot
    MODEL acc
    SOURCES main.cpp
    CATEGORIES imaging
)
