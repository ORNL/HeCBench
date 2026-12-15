# logan-hip/CMakeLists.txt

# 100k.txt is shared by all backends (src/data/logan/DATA-NOTICE). Unlike
# UNZIPFILE, extract.sh skips the 1.2 GB extraction when 100k.txt is up to date.
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/logan/extract.sh")

add_hecbench_benchmark(
    NAME logan
    MODEL hip
    SOURCES src/main.cu src/seed.cu src/score.cu src/logan_functions.cu
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src
    COMPILE_OPTIONS -fgpu-rdc -DADAPTABLE
    LINK_LIBRARIES -fopenmp -fgpu-rdc --hip-link
    CATEGORIES bioinformatics
)
