# cm-hip/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../cm-cuda")

# The cudaMap reference files (636 MB download, 2.6 GB extracted) are shared by all
# backends (src/data/cm/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/cm/fetch.sh")

add_hecbench_benchmark(
    NAME cm
    MODEL hip
    SOURCES ${INC_DIR}/main.cpp process.cu ${INC_DIR}/io.cpp
    CATEGORIES bioinformatics
)
