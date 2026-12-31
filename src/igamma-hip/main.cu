// Regularized incomplete gamma functions, the derivative with respect to a, and
// the derivative of a gamma sample, with broadcasting of the inputs.
// See igamma.h for the origin of the kernels.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <hip/hip_runtime.h>

#include "../igamma-cuda/igamma.h"
#include "../igamma-cuda/reference.h"

#define BLOCK_SIZE 256

// The inputs have the shape of the output, or one of them has one element.
template <typename T, Function function>
__global__ void igamma_kernel(const Layout layout, const size_t n,
                              const T *__restrict__ a, const T *__restrict__ x,
                              T *__restrict__ output) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    output[i] = evaluate<T, function>(a[layout == SCALAR_A ? 0 : i],
                                      x[layout == SCALAR_X ? 0 : i]);
}

template <typename T, Function function>
__global__ void igamma_broadcast_kernel(const Shapes shapes, const size_t n,
                                        const T *__restrict__ a,
                                        const T *__restrict__ x,
                                        T *__restrict__ output) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    size_t a_index, x_index;
    broadcast_index(shapes, i, a_index, x_index);
    output[i] = evaluate<T, function>(a[a_index], x[x_index]);
  }
}

template <typename T, Function function>
void launch(const Layout layout, const Shapes &shapes, const size_t n,
            const T *a, const T *x, T *output) {
  const unsigned int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  if (layout == BROADCAST)
    igamma_broadcast_kernel<T, function><<<blocks, BLOCK_SIZE>>>(shapes, n, a, x, output);
  else
    igamma_kernel<T, function><<<blocks, BLOCK_SIZE>>>(layout, n, a, x, output);
}

template <typename T, Function function>
bool run_function(const Layout layout, const Shapes &shapes,
                  const std::vector<T> &a, const std::vector<T> &x,
                  const T *d_a, const T *d_x, T *d_output, int repeat) {
  const size_t n = output_size(layout, a.size(), shapes);
  // The last element serves as the scalar.
  if (layout == SCALAR_A) d_a += a.size() - 1;
  if (layout == SCALAR_X) d_x += x.size() - 1;

  // Verification doubles as warmup
  launch<T, function>(layout, shapes, n, d_a, d_x, d_output);
  std::vector<T> output(n);
  hipMemcpy(output.data(), d_output, n * sizeof(T), hipMemcpyDeviceToHost);
  const bool ok = verify(function, layout, shapes, a, x, output);

  hipDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    launch<T, function>(layout, shapes, n, d_a, d_x, d_output);
  hipDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  report_time<T>(function, layout, time, repeat);
  return ok;
}

template <typename T>
bool run(size_t n, int repeat) {
  std::vector<T> a(n), x(n);
  make_inputs(a, x);

  T *d_a, *d_x, *d_output;
  hipMalloc(&d_a, n * sizeof(T));
  hipMalloc(&d_x, n * sizeof(T));
  hipMalloc(&d_output, n * sizeof(T));
  hipMemcpy(d_a, a.data(), n * sizeof(T), hipMemcpyHostToDevice);
  hipMemcpy(d_x, x.data(), n * sizeof(T), hipMemcpyHostToDevice);

  const Shapes shapes = make_shapes(n);
  bool ok = true;
  for (Layout layout : {SAME_SHAPE, SCALAR_A, SCALAR_X, BROADCAST}) {
    ok &= run_function<T, IGAMMA>(layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMAC>(layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMA_GRAD_A>(layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMA_SAMPLE_GRAD_A>(layout, shapes, a, x, d_a, d_x, d_output, repeat);
  }

  hipFree(d_a);
  hipFree(d_x);
  hipFree(d_output);
  return ok;
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const long n = atol(argv[1]);
  const int repeat = atoi(argv[2]);
  if (n <= 0 || repeat <= 0) {
    printf("The arguments must be positive\n");
    return 1;
  }

  bool ok = run<float>(n, repeat);
  ok &= run<double>(n, repeat);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
