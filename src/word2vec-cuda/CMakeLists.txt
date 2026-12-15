# word2vec-cuda/CMakeLists.txt

# text8 (100 MB) is shared by all backends (src/data/word2vec/DATA-NOTICE).
FETCHDATA("${CMAKE_CURRENT_LIST_DIR}/../data/word2vec/fetch.sh")

add_hecbench_benchmark(
    NAME word2vec
    MODEL cuda
    SOURCES cbow.cu word2vec.cu
    CATEGORIES ml
    LINK_LIBRARIES pthread
)
