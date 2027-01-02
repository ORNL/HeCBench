# pdlp-sycl/CMakeLists.txt

add_hecbench_benchmark(
  NAME pdlp
  MODEL sycl
  SOURCES main.cpp
  CATEGORIES math
  COMPILE_OPTIONS -DUSE_EVENTLESS_ENQUEUE -qmkl=parallel
  LINK_LIBRARIES -qmkl=parallel
  TEST_ARGS 50 1000 1
  TEST_REGEX "PASS"
)
