# car-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME car
    MODEL acc
    SOURCES main.cpp
    # No fused multiply-add on the host or the GPU, as in Makefile.nvc: rounding
    # differences alone would bring the RMSE to the tolerance of the check.
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:NVHPC>:-Mnofma> $<$<CXX_COMPILER_ID:NVHPC>:-gpu=nofma>
    CATEGORIES imaging
)
