# curlcurl-sycl/CMakeLists.txt

# Intel targets use oneMKL. NVIDIA and AMD targets use oneMath with the cuBLAS or
# rocBLAS backend.
set(HECBENCH_ONEMATH_ROOT "" CACHE PATH "oneMath install prefix for SYCL on NVIDIA and AMD")

if(HECBENCH_SYCL_TARGET MATCHES "nvptx|amdgcn")
    if(NOT HECBENCH_ONEMATH_ROOT)
        message(STATUS "Skipping curlcurl-sycl (set HECBENCH_ONEMATH_ROOT)")
        return()
    endif()
    if(HECBENCH_SYCL_TARGET MATCHES "nvptx")
        set(CURLCURL_ONEMATH_BACKEND onemath_blas_cublas)
    else()
        set(CURLCURL_ONEMATH_BACKEND onemath_blas_rocblas)
    endif()
    set(CURLCURL_COMPILE_OPTIONS -DUSE_ONEMATH)
    set(CURLCURL_INCLUDE_DIRS ${HECBENCH_ONEMATH_ROOT}/include)
    set(CURLCURL_LINK_LIBRARIES
        -L${HECBENCH_ONEMATH_ROOT}/lib -Wl,-rpath,${HECBENCH_ONEMATH_ROOT}/lib
        -lonemath -l${CURLCURL_ONEMATH_BACKEND})
else()
    set(CURLCURL_COMPILE_OPTIONS -qmkl=parallel)
    set(CURLCURL_INCLUDE_DIRS "")
    set(CURLCURL_LINK_LIBRARIES -qmkl=parallel)
endif()

add_hecbench_benchmark(
    NAME curlcurl
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES simulation
    COMPILE_OPTIONS ${CURLCURL_COMPILE_OPTIONS}
    INCLUDE_DIRS ${CURLCURL_INCLUDE_DIRS}
    LINK_LIBRARIES ${CURLCURL_LINK_LIBRARIES}
)
