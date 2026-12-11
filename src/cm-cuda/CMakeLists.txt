# cm-cuda/CMakeLists.txt

# The cudaMap reference files (636 MB download, 2.6 GB extracted) are shared by all
# backends (src/data/cm/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/cm/fetch.sh")

add_hecbench_benchmark(
    NAME cm
    MODEL cuda
    SOURCES io.cpp main.cpp process.cu
    CATEGORIES bioinformatics
)
