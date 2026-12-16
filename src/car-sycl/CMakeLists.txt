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

# Intel's OpenCL/Level Zero backend uses an approximate fp32 divide unless asked
# otherwise. The option is passed to the JIT compiler of spir64 device images.
if(TARGET car-sycl AND NOT SYCL_COMPILER_TYPE STREQUAL "hipSYCL" AND
   (NOT HECBENCH_SYCL_TARGET OR HECBENCH_SYCL_TARGET STREQUAL "spir64"))
    target_link_options(car-sycl PRIVATE
        "SHELL:-Xs -cl-fp32-correctly-rounded-divide-sqrt")
endif()
