# car-omp/CMakeLists.txt
#
# Disable FP contraction so the CPU reference and the offloaded kernel
# agree. nvc++ uses -Mnofma (Makefile.nvc); clang, gcc, and icpx use
# -ffp-contract=off.

if(CMAKE_CXX_COMPILER_ID MATCHES "NVHPC|PGI")
    set(CAR_FP_CONTRACT -Mnofma)
else()
    set(CAR_FP_CONTRACT -ffp-contract=off)
endif()

add_hecbench_benchmark(
    NAME car
    MODEL omp
    SOURCES main.cpp
    CATEGORIES imaging
    COMPILE_OPTIONS ${CAR_FP_CONTRACT}
)
