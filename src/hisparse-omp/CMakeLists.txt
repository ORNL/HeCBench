# hisparse-omp/CMakeLists.txt

add_hecbench_benchmark(
    NAME hisparse
    MODEL omp
    SOURCES main.cpp hisparse_kernels.cpp
    CATEGORIES ml
    TEST_ARGS 8 256 1
    TEST_REGEX "PASS"
)

if(TARGET hisparse-omp AND CMAKE_CXX_COMPILER_ID MATCHES "^(NVHPC|PGI)$")
    target_compile_options(hisparse-omp PRIVATE -cuda)
    target_link_options(hisparse-omp PRIVATE -cuda)
endif()
