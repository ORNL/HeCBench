# stencil-tc-sycl/CMakeLists.txt

# AMD joint_matrix needs a DPC++ that includes intel/llvm#22682 (see main.cpp).
set(STENCIL_TC_SYCL_OPTIONS "")

# Optional: also benchmark the stencil as a oneDNN convolution when oneDNN is
# found (set ONEDNN_HOME or CMAKE_PREFIX_PATH to help the search). At run time a
# oneDNN GPU engine is required; otherwise that part is skipped.
find_path(STENCIL_TC_ONEDNN_INCLUDE dnnl.hpp
    HINTS $ENV{ONEDNN_HOME} ${ONEDNN_HOME} PATH_SUFFIXES include)
find_library(STENCIL_TC_ONEDNN_LIB dnnl
    HINTS $ENV{ONEDNN_HOME} ${ONEDNN_HOME} PATH_SUFFIXES lib lib64)

set(STENCIL_TC_ONEDNN_INCLUDES "")
set(STENCIL_TC_ONEDNN_LIBS "")
if(STENCIL_TC_ONEDNN_INCLUDE AND STENCIL_TC_ONEDNN_LIB)
    list(APPEND STENCIL_TC_SYCL_OPTIONS -DUSE_ONEDNN=1)
    set(STENCIL_TC_ONEDNN_INCLUDES ${STENCIL_TC_ONEDNN_INCLUDE})
    set(STENCIL_TC_ONEDNN_LIBS ${STENCIL_TC_ONEDNN_LIB})
endif()

add_hecbench_benchmark(
    NAME stencil-tc
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES imaging
    COMPILE_OPTIONS ${STENCIL_TC_SYCL_OPTIONS}
    INCLUDE_DIRS ${STENCIL_TC_ONEDNN_INCLUDES}
    LINK_LIBRARIES ${STENCIL_TC_ONEDNN_LIBS}
)
