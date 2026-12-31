# igamma-sycl/CMakeLists.txt

add_hecbench_benchmark(
  NAME igamma
  MODEL sycl
  SOURCES main.cpp
  CATEGORIES math
  COMPILE_OPTIONS -DUSE_EVENTLESS_ENQUEUE
  TEST_ARGS 65536 10
  TEST_REGEX "PASS"
)
