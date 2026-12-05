# stencil-tc-hip/CMakeLists.txt

# This kernel uses rocWMMA's wave64 path. RDNA presets cannot build/run it
# with the required matrix instructions and wavefront layout.
if(HECBENCH_ENABLE_HIP)
    foreach(arch IN LISTS HECBENCH_HIP_ARCH)
        if(arch MATCHES "^gfx1[0-9]")
            message(STATUS "Skipping stencil-tc-hip (requires CDNA wave64 rocWMMA; requested RDNA ${arch})")
            return()
        endif()
    endforeach()
endif()

# Optional: also benchmark the stencil as a MIOpen convolution when MIOpen is
# found (set ROCM_PATH or CMAKE_PREFIX_PATH to help the search).
find_path(STENCIL_TC_MIOPEN_INCLUDE miopen/miopen.h
    HINTS $ENV{ROCM_PATH} /opt/rocm PATH_SUFFIXES include)
find_library(STENCIL_TC_MIOPEN_LIB MIOpen
    HINTS $ENV{ROCM_PATH} /opt/rocm PATH_SUFFIXES lib lib64)

set(STENCIL_TC_MIOPEN_OPTIONS "")
set(STENCIL_TC_MIOPEN_INCLUDES "")
set(STENCIL_TC_MIOPEN_LIBS "")
set(STENCIL_TC_INT_STRIDE_LIBRARY "")
if(STENCIL_TC_MIOPEN_INCLUDE AND STENCIL_TC_MIOPEN_LIB)
    set(STENCIL_TC_MIOPEN_OPTIONS -DUSE_MIOPEN=1)
    set(STENCIL_TC_MIOPEN_INCLUDES ${STENCIL_TC_MIOPEN_INCLUDE})
    set(STENCIL_TC_MIOPEN_LIBS ${STENCIL_TC_MIOPEN_LIB})
    set(STENCIL_TC_INT_STRIDE_LIBRARY MIOpen)
endif()

add_hecbench_benchmark(
    NAME stencil-tc
    MODEL hip
    SOURCES main.cu
    CATEGORIES imaging
    COMPILE_OPTIONS ${STENCIL_TC_MIOPEN_OPTIONS}
    INCLUDE_DIRS ${STENCIL_TC_MIOPEN_INCLUDES}
    LINK_LIBRARIES ${STENCIL_TC_MIOPEN_LIBS}
)

include(../stencil-tc-cuda/StencilTests.cmake)
stencil_tc_add_tests(hip "${STENCIL_TC_INT_STRIDE_LIBRARY}")
