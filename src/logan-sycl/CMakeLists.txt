# logan-sycl/CMakeLists.txt

# 100k.txt is shared by all backends (src/data/logan/DATA-NOTICE). Unlike
# UNZIPFILE, extract.sh skips the 1.2 GB extraction when 100k.txt is up to date.
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/logan/extract.sh")

add_hecbench_benchmark(
    NAME logan
    MODEL sycl
    SOURCES
        src/main.cpp
        src/seed.cpp
        src/score.cpp
        src/logan_functions.cpp
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src
    COMPILE_OPTIONS -fopenmp -DADAPTABLE
    CATEGORIES bioinformatics
    LINK_LIBRARIES -fopenmp
)
