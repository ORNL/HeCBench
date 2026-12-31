# crc64-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME crc64
    MODEL acc
    SOURCES CRC64.cpp CRC64Test.cpp
    CATEGORIES encoding
)
