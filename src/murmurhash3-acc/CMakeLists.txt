# murmurhash3-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME murmurhash3
    MODEL acc
    SOURCES murmurhash3.cpp
    CATEGORIES encoding
)
