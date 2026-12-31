/*
   Kernels for data permute 
 */

#include <stdio.h>
#include <stdlib.h>
#include "common.hpp"
#include "../permute-cuda/reference.h"

// CPU code reference
void permuate_cpu(float *inp, float *q, float *k, float *v, int B, int T, int C, int NH) {
  int i = 0;
  for (int b = 0; b < B; b++) {
    for (int n = 0; n < NH; n++) {
      for (int t = 0; t < T; t++) {
        for (int c = n * (C/NH); c < (n+1)*(C/NH); c++) {
          q[i] = inp[b * T * 3 * C + t * 3 * C + c];
          k[i] = inp[b * T * 3 * C + t * 3 * C + C + c];
          v[i] = inp[b * T * 3 * C + t * 3 * C + 2*C + c];
          i++;
        }}}}
}

void permute_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    float* __restrict__ V,
    const float* inp,
    int B, int T, int NH, int d, const sycl::nd_item<1> &item) {
  // okay so now, this kernel wants Q,K,V to all be of shape (B, NH, T, d)
  // but instead, we have a single tensor QKV (inp) of shape (B, T, 3, NH, d)
  int idx = item.get_global_id(0);

  // Q[b][nh_][n][d_] = inp[b][n][0][nh_][d_]
  int C = NH * d;

  if (idx < B * C * T) {
    int b = idx / (C * T);
    int rest = idx % (C * T);
    int nh_ = rest / (T * d);
    rest = rest % (T * d);
    int n = rest / d;
    int d_ = rest % d;

    int inp_idx = \
            (b * T * 3 * C)
            +   (n * 3 * C)
            +       (0 * C)
            +          (nh_ * d)
            +                d_;

    Q[idx] = inp[inp_idx];
    K[idx] = inp[inp_idx + C];
    V[idx] = inp[inp_idx + 2 * C];
  }
}

void permute (sycl::queue &q, float* out, const float* inp,
              int B, int T, int C, int NH,
              const int block_size)
{
  // inp is (B, T, 3C) QKV
  int HS = C / NH; // head size

  // permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
  float *Q, *K, *V;
  Q = out + 0 * B * T * C;
  K = out + 1 * B * T * C;
  V = out + 2 * B * T * C;
  int total_threads = B * T * C;
  int num_blocks = ceil_div(total_threads, block_size);
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size),
                        sycl::range<1>(block_size)),
      [=](sycl::nd_item<1> item) {
        permute_kernel(Q, K, V, inp, B, T, NH, HS, item);
  }).wait();
}

int main(int argc, char **argv) {
  if (argc != 3) {
    printf("Usage: %s <batch size> <repeat>\n", argv[0]);
    return 1;
  }
  const int B = atoi(argv[1]);
  const int repeat_times = atoi(argv[2]);

  const int T = 1024;
  const int C = 768;
  const int NH = 12;

  size_t S = (size_t)B * T * C;

  // create host memory of random numbers
  float* inp = make_random_float(S * 3);
  float* out = make_random_float(S * 3);
  float* Q = make_random_float(S);
  float* K = make_random_float(S);
  float* V = make_random_float(S);

  permuate_cpu(inp, Q, K, V, B, T, C, NH);

  // move to GPU
#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  float *d_inp, *d_out;
  d_inp = sycl::malloc_device<float>(S * 3, q);
  q.memcpy(d_inp, inp, S * 3 * sizeof(float));
  d_out = sycl::malloc_device<float>(S * 3, q);

  int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  bool ok = true;

  for (int block_size : block_sizes) {
    printf("Checking block size %d.\n", block_size);
    // clear the output so that a previous result cannot hide an error
    q.memset(d_out, 0, S * 3 * sizeof(float));
    permute (q, d_out, d_inp, B, T, C, NH, block_size);
    q.memcpy(out, d_out, S * 3 * sizeof(float)).wait();
    ok &= verify(out, Q, "q", S);
    ok &= verify(out + S, K, "k", S);
    ok &= verify(out + 2 * S, V, "v", S);
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  printf("Starting benchmarks.\n\n");

  // benchmark speed of the kernel
  for (int block_size : block_sizes) {
    float elapsed_time = benchmark_kernel(repeat_times, permute,
        q, d_out, d_inp, B, T, C, NH, block_size);

    printf("block_size %4d | time %f ms\n", block_size, elapsed_time);
  }

  // free memory
  free(inp);
  free(Q);
  free(K);
  free(V);
  free(out);
  sycl::free(d_inp, q);
  sycl::free(d_out, q);

  return ok ? 0 : 1;
}
