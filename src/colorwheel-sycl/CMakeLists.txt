# colorwheel-sycl/CMakeLists.txt

add_hecbench_benchmark(
    NAME colorwheel
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES imaging
)

# Intel's OpenCL/Level Zero backend uses an approximate fp32 sqrt unless asked
# otherwise. The option is passed to the JIT compiler of spir64 device images.
if(TARGET colorwheel-sycl AND NOT SYCL_COMPILER_TYPE STREQUAL "hipSYCL" AND
   (NOT HECBENCH_SYCL_TARGET OR HECBENCH_SYCL_TARGET STREQUAL "spir64"))
    target_link_options(colorwheel-sycl PRIVATE
        "SHELL:-Xs -cl-fp32-correctly-rounded-divide-sqrt")
endif()
