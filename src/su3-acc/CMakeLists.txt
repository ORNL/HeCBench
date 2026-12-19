# su3-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME su3
    MODEL acc
    SOURCES su3_nn_bench.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DMILC_COMPLEX
    CATEGORIES simulation
)
