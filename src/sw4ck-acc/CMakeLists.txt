# sw4ck-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME sw4ck
    MODEL acc
    SOURCES main.cpp curvilinear4sg.cpp
    CATEGORIES simulation
)
