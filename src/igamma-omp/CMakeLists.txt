# igamma-omp/CMakeLists.txt

add_hecbench_benchmark(
  NAME igamma
  MODEL omp
  SOURCES main.cpp
  CATEGORIES math
  TEST_ARGS 65536 10
  TEST_REGEX "PASS"
)
