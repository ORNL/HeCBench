# md-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME md
    MODEL acc
    SOURCES main.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DSINGLE_PRECISION
    CATEGORIES simulation
)
