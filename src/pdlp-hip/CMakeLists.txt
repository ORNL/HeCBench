# pdlp-hip/CMakeLists.txt

add_hecbench_benchmark(
  NAME pdlp
  MODEL hip
  SOURCES main.cu
  CATEGORIES math
  LINK_LIBRARIES hipblas hipsparse
  TEST_ARGS 50 1000 1
  TEST_REGEX "PASS"
)
