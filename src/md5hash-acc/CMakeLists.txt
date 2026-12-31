# md5hash-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME md5hash
    MODEL acc
    SOURCES MD5Hash.cpp
    CATEGORIES encoding
)
