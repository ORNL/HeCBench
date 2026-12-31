# winograd-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME winograd
    MODEL acc
    SOURCES main.cpp utils.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DMAP_SIZE=1024
    CATEGORIES ml
)
