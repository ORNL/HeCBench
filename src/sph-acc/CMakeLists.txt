# sph-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME sph
    MODEL acc
    SOURCES fileio.cpp fluid.cpp geometry.cpp
    CATEGORIES simulation
)
