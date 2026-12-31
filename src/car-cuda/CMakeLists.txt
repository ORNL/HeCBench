# car-cuda/CMakeLists.txt
#
# -fmad=false and -ffp-contract=off keep device and host FP contraction
# identical so the CPU reference and GPU kernels (same source) agree.

add_hecbench_benchmark(
    NAME car
    MODEL cuda
    SOURCES main.cu
    CATEGORIES imaging
    COMPILE_OPTIONS -fmad=false -Xcompiler=-ffp-contract=off
)
