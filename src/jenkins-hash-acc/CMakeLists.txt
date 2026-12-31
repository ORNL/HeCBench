# jenkins-hash-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME jenkins-hash
    MODEL acc
    SOURCES main.cpp
    CATEGORIES encoding
)
