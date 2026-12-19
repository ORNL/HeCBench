# deredundancy-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME deredundancy
    MODEL acc
    SOURCES main.cpp utils.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DACC_REDUCE
    CATEGORIES bioinformatics
)
