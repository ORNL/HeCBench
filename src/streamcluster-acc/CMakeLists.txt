# streamcluster-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME streamcluster
    MODEL acc
    SOURCES streamcluster.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DPROFILE_TMP
    CATEGORIES ml
)
