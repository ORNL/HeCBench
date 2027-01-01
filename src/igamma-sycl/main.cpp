// Regularized incomplete gamma functions, the derivative with respect to a, and
// the derivative of a gamma sample, with broadcasting of the inputs.
// See igamma.h for the origin of the kernels.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>

#include "../include/sycl_enqueue.h"
#include "../igamma-cuda/igamma.h"
#include "../igamma-cuda/reference.h"

#define BLOCK_SIZE 256

// The inputs have the shape of the output, or one of them has one element.
template <typename T, Function function>
void igamma_kernel(sycl::queue &q, const Layout layout, const size_t n,
                   const T *a, const T *x, T *output) {
  const size_t groups = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  submit(q, [&](sycl::handler &h) {
    nd_launch(h, sycl::nd_range<1>(groups * BLOCK_SIZE, BLOCK_SIZE),
              [=](sycl::nd_item<1> item) {
      const size_t i = item.get_global_id(0);
      if (i < n)
        output[i] = evaluate<T, function>(a[layout == SCALAR_A ? 0 : i],
                                          x[layout == SCALAR_X ? 0 : i]);
    });
  });
}

template <typename T, Function function>
void igamma_broadcast_kernel(sycl::queue &q, const Shapes shapes, const size_t n,
                             const T *a, const T *x, T *output) {
  const size_t groups = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  submit(q, [&](sycl::handler &h) {
    nd_launch(h, sycl::nd_range<1>(groups * BLOCK_SIZE, BLOCK_SIZE),
              [=](sycl::nd_item<1> item) {
      const size_t i = item.get_global_id(0);
      if (i < n) {
        size_t a_index, x_index;
        broadcast_index(shapes, i, a_index, x_index);
        output[i] = evaluate<T, function>(a[a_index], x[x_index]);
      }
    });
  });
}

template <typename T, Function function>
void launch(sycl::queue &q, const Layout layout, const Shapes &shapes,
            const size_t n, const T *a, const T *x, T *output) {
  if (layout == BROADCAST)
    igamma_broadcast_kernel<T, function>(q, shapes, n, a, x, output);
  else
    igamma_kernel<T, function>(q, layout, n, a, x, output);
}

template <typename T, Function function>
bool run_function(sycl::queue &q, const Layout layout, const Shapes &shapes,
                  const std::vector<T> &a, const std::vector<T> &x,
                  const T *d_a, const T *d_x, T *d_output, int repeat) {
  const size_t n = output_size(layout, a.size(), shapes);
  // The last element serves as the scalar.
  if (layout == SCALAR_A) d_a += a.size() - 1;
  if (layout == SCALAR_X) d_x += x.size() - 1;

  // Verification doubles as warmup
  launch<T, function>(q, layout, shapes, n, d_a, d_x, d_output);
  std::vector<T> output(n);
  q.memcpy(output.data(), d_output, n * sizeof(T)).wait();
  const bool ok = verify(function, layout, shapes, a, x, output);

  q.wait();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    launch<T, function>(q, layout, shapes, n, d_a, d_x, d_output);
  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  report_time<T>(function, layout, time, repeat);
  return ok;
}

template <typename T>
bool run(sycl::queue &q, size_t n, int repeat) {
  std::vector<T> a(n), x(n);
  make_inputs(a, x);

  T *d_a = sycl::malloc_device<T>(n, q);
  T *d_x = sycl::malloc_device<T>(n, q);
  T *d_output = sycl::malloc_device<T>(n, q);
  q.memcpy(d_a, a.data(), n * sizeof(T));
  q.memcpy(d_x, x.data(), n * sizeof(T));

  const Shapes shapes = make_shapes(n);
  bool ok = true;
  for (Layout layout : {SAME_SHAPE, SCALAR_A, SCALAR_X, BROADCAST}) {
    ok &= run_function<T, IGAMMA>(q, layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMAC>(q, layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMA_GRAD_A>(q, layout, shapes, a, x, d_a, d_x, d_output, repeat);
    ok &= run_function<T, IGAMMA_SAMPLE_GRAD_A>(q, layout, shapes, a, x, d_a, d_x, d_output, repeat);
  }

  q.wait();
  sycl::free(d_a, q);
  sycl::free(d_x, q);
  sycl::free(d_output, q);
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

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  bool ok = run<float>(q, n, repeat);
  if (q.get_device().has(sycl::aspect::fp64))
    ok &= run<double>(q, n, repeat);
  else
    printf("The device does not support double precision; skipped\n");
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
