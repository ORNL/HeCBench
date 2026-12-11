# frna-hip/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../frna-cuda")

# The inputs (tracked by DVC) are extracted once, in prna-cuda, and shared by prna-* and frna-*.
set(PRNA_DATA_DIR "${CMAKE_CURRENT_LIST_DIR}/../prna-cuda")
if(NOT EXISTS "${PRNA_DATA_DIR}/data_tables")
    UNZIPFILE("${PRNA_DATA_DIR}/data_tables.tar.gz")
endif()
if(NOT EXISTS "${PRNA_DATA_DIR}/HIV1-NL43.seq")
    UNZIPFILE("${PRNA_DATA_DIR}/HIV1-NL43.tar.gz")
endif()
if(NOT EXISTS "${PRNA_DATA_DIR}/test.seq")
    UNZIPFILE("${PRNA_DATA_DIR}/test.tar.gz")
endif()

add_hecbench_benchmark(
    NAME frna
    MODEL hip
    SOURCES frna.cu
            ${INC_DIR}/main.c
            ${INC_DIR}/fbase.c
            ${INC_DIR}/fparam.c
            ${INC_DIR}/util.c
    CATEGORIES bioinformatics
    COMPILE_OPTIONS -DINT -ffast-math
)
