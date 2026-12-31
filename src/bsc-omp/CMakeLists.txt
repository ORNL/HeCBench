# bsc-omp/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../bsc-cuda")

add_hecbench_benchmark(
    NAME bsc
    MODEL omp
    SOURCES main.cpp ${INC_DIR}/block_sparse_cholesky_analysis.cpp
    CATEGORIES robotics
    # nvc++ adds a master warp to each team (256 + 32 threads); past about 168 registers per
    # thread it launches 256 threads, too few for the team kernels (see Makefile.nvc)
    # amdclang++: hardware float atomics on the coarse-grained device allocations
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:NVHPC>:-gpu=maxregcount:96>
                    $<$<CXX_COMPILER_ID:Clang>:-munsafe-fp-atomics>
    TEST_ARGS 150 150 6 1 100
    TEST_REGEX "PASS"
)
