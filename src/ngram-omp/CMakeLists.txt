# ngram-omp/CMakeLists.txt

add_hecbench_benchmark(
  NAME ngram
  MODEL omp
  SOURCES main.cpp
  CATEGORIES ml
  TEST_ARGS 256 256 32000 3 10
  TEST_REGEX "PASS"
)
