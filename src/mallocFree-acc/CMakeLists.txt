# mallocFree-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME mallocFree
    MODEL acc
    SOURCES main.cpp
    # as Makefile.nvc defines by default
    COMPILE_OPTIONS -DUM
    CATEGORIES language
)
