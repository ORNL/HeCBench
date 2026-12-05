# hisparse-omp/CMakeLists.txt

if(CMAKE_CXX_COMPILER_ID MATCHES "^(NVHPC|PGI)$")
    message(STATUS "Skipping hisparse-omp: NVHPC lacks the required device-accessible host allocator")
    return()
endif()

add_hecbench_benchmark(
    NAME hisparse
    MODEL omp
    SOURCES main.cpp hisparse_kernels.cpp
    CATEGORIES ml
    TEST_ARGS 8 256 1
    TEST_REGEX "PASS"
)
