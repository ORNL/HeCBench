# nbody-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME nbody
    MODEL acc
    SOURCES GSimulation.cpp main.cpp
    CATEGORIES simulation
)
