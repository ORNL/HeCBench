# fluidSim-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME fluidSim
    MODEL acc
    SOURCES kernels.cpp main.cpp
    CATEGORIES simulation
    COMPILE_OPTIONS -DVERIFY
)
