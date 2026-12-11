# multimaterial-cuda/CMakeLists.txt

# volfrac.dat (751 MB) is extracted once, here, and linked into the other backends.
if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/volfrac.dat")
    UNZIPFILE("${CMAKE_CURRENT_LIST_DIR}/volfrac.dat.tgz")
endif()

add_hecbench_benchmark(
    NAME multimaterial
    MODEL cuda
    SOURCES compact.cu full_matrix.cu multimat.cu
    CATEGORIES simulation
)
