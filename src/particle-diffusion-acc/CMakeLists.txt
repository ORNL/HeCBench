# particle-diffusion-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME particle-diffusion
    MODEL acc
    SOURCES motionsim.cpp
    CATEGORIES simulation
)
