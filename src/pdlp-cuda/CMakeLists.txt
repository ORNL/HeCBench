# pdlp-cuda/CMakeLists.txt

add_hecbench_benchmark(
  NAME pdlp
  MODEL cuda
  SOURCES main.cu
  CATEGORIES math
  COMPILE_OPTIONS --extended-lambda --expt-relaxed-constexpr
  LINK_LIBRARIES cublas cusparse
  TEST_ARGS 50 1000 1
  TEST_REGEX "PASS"
)
