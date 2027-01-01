# ngram-sycl/CMakeLists.txt

add_hecbench_benchmark(
  NAME ngram
  MODEL sycl
  SOURCES main.cpp
  CATEGORIES ml
  COMPILE_OPTIONS -DUSE_EVENTLESS_ENQUEUE
  TEST_ARGS 256 256 32000 3 10
  TEST_REGEX "PASS"
)
