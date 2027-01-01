# igamma-hip/CMakeLists.txt

add_hecbench_benchmark(
  NAME igamma
  MODEL hip
  SOURCES main.cu
  CATEGORIES math
  TEST_ARGS 65536 10
  TEST_REGEX "PASS"
)
