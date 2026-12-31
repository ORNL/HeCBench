# adamw-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME adamw
    MODEL acc
    SOURCES main.cpp
    # No fused multiply-add on the host or the GPU, as in Makefile.nvc: the
    # 4-bit quantization makes rounding differences visible in the check.
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:NVHPC>:-Mnofma> $<$<CXX_COMPILER_ID:NVHPC>:-gpu=nofma>
    CATEGORIES ml
)
