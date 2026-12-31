# cfd-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME cfd
    MODEL acc
    SOURCES euler3d.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DOUTPUT
    CATEGORIES simulation
)
