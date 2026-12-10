# stencil-tc-cuda/CMakeLists.txt

# FP16 WMMA requires Volta (sm_70) or newer. Do not register this target
# when any requested device image would have to be built for an older GPU.
if(HECBENCH_ENABLE_CUDA)
    foreach(arch IN LISTS HECBENCH_CUDA_ARCH)
        if(arch MATCHES "^(sm_|compute_)?([0-9]+)(-real|-virtual)?$")
            if(CMAKE_MATCH_2 LESS 70)
                message(STATUS "Skipping stencil-tc-cuda (FP16 WMMA requires sm_70 or newer; requested ${arch})")
                return()
            endif()
        endif()
    endforeach()
endif()

# Optional: also benchmark the stencil as a cuDNN convolution when cuDNN is found
# (set CUDNN_HOME or CMAKE_PREFIX_PATH to help the search).
find_path(STENCIL_TC_CUDNN_INCLUDE cudnn.h
    HINTS $ENV{CUDNN_HOME} ${CUDNN_HOME} ${CUDAToolkit_ROOT} $ENV{CUDA_HOME}
    PATH_SUFFIXES include)
find_library(STENCIL_TC_CUDNN_LIB cudnn
    HINTS $ENV{CUDNN_HOME} ${CUDNN_HOME} ${CUDAToolkit_ROOT} $ENV{CUDA_HOME}
    PATH_SUFFIXES lib lib64)

set(STENCIL_TC_CUDNN_OPTIONS "")
set(STENCIL_TC_CUDNN_INCLUDES "")
set(STENCIL_TC_CUDNN_LIBS "")
set(STENCIL_TC_INT_STRIDE_LIBRARY "")
if(STENCIL_TC_CUDNN_INCLUDE AND STENCIL_TC_CUDNN_LIB)
    set(STENCIL_TC_CUDNN_OPTIONS -DUSE_CUDNN=1)
    set(STENCIL_TC_CUDNN_INCLUDES ${STENCIL_TC_CUDNN_INCLUDE})
    set(STENCIL_TC_CUDNN_LIBS ${STENCIL_TC_CUDNN_LIB})
    set(STENCIL_TC_INT_STRIDE_LIBRARY cuDNN)
endif()

add_hecbench_benchmark(
    NAME stencil-tc
    MODEL cuda
    SOURCES main.cu
    CATEGORIES imaging
    COMPILE_OPTIONS ${STENCIL_TC_CUDNN_OPTIONS}
    INCLUDE_DIRS ${STENCIL_TC_CUDNN_INCLUDES}
    LINK_LIBRARIES ${STENCIL_TC_CUDNN_LIBS}
)

include(StencilTests.cmake)
stencil_tc_add_tests(cuda "${STENCIL_TC_INT_STRIDE_LIBRARY}")
