# dslash-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME dslash
    MODEL acc
    SOURCES dslash.cpp kernels.cpp main.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DMILC_COMPLEX -DLDIM=32 -DPRECISION=1
    CATEGORIES simulation
)
