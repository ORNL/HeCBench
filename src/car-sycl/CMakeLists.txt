# car-sycl/CMakeLists.txt
#
# -ffp-contract=off keeps device and host FP contraction identical so the
# CPU reference and GPU kernels (same source) agree.

add_hecbench_benchmark(
    NAME car
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES imaging
    COMPILE_OPTIONS -ffp-contract=off
)
