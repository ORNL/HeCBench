# multimaterial-sycl/CMakeLists.txt

# volfrac.dat (751 MB) is extracted once, in multimaterial-cuda, and linked here.
set(MULTIMATERIAL_CUDA_DIR "${CMAKE_CURRENT_LIST_DIR}/../multimaterial-cuda")
if(NOT EXISTS "${MULTIMATERIAL_CUDA_DIR}/volfrac.dat")
    UNZIPFILE("${MULTIMATERIAL_CUDA_DIR}/volfrac.dat.tgz")
endif()
file(CREATE_LINK "../multimaterial-cuda/volfrac.dat" "${CMAKE_CURRENT_LIST_DIR}/volfrac.dat" SYMBOLIC)

add_hecbench_benchmark(
    NAME multimaterial
    MODEL sycl
    SOURCES compact.cpp full_matrix.cpp multimat.cpp
    CATEGORIES simulation
)
