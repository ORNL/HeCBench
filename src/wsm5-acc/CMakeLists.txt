# wsm5-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME wsm5
    MODEL acc
    SOURCES main.cpp
    CATEGORIES simulation
    COMPILE_OPTIONS -DMKX=4
)
