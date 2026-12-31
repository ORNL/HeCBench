# igamma-cuda/CMakeLists.txt

add_hecbench_benchmark(
  NAME igamma
  MODEL cuda
  SOURCES main.cu
  CATEGORIES math
  TEST_ARGS 65536 10
  TEST_REGEX "PASS"
)
