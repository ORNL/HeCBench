# ngram-cuda/CMakeLists.txt

add_hecbench_benchmark(
  NAME ngram
  MODEL cuda
  SOURCES main.cu
  CATEGORIES ml
  TEST_ARGS 256 256 32000 3 10
  TEST_REGEX "PASS"
)
