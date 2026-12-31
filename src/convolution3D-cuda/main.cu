/*
  Reference
  Chapter 16 in Programming massively parallel processors,
  A hands-on approach (D. Kirk and W. Hwu)
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define TILE_WIDTH 16

#define II(n,c,h,w) ((n)*C*Hin*Win+(c)*Hin*Win+(h)*Win+w)
#define WI(n,c,h,w) ((n)*C*K*K+(c)*K*K+(h)*K+w)
#define OI(n,c,h,w) ((n)*M*Hout*Wout+(c)*Hout*Wout+(h)*Wout+w)

#define checkCUDA(expression)                                              \
  do {                                                                     \
    cudaError_t status = (expression);                                     \
    if (status != cudaSuccess) {                                           \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                << cudaGetErrorString(status) << std::endl;                \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

#ifdef CUDNN_CONV
#include <cudnn.h>
#define checkCUDNN(expression)                               \
  {                                                          \
    cudnnStatus_t status = (expression);                     \
    if (status != CUDNN_STATUS_SUCCESS) {                    \
      std::cerr << "Error on line " << __LINE__ << ": "      \
                << cudnnGetErrorString(status) << std::endl; \
    }                                                        \
  }
#endif

template <typename T>
bool verify (const T* Y, const T* Y_ref, size_t Y_size, bool library = false)
{
  // The kernels accumulate in float like the reference, so only the rounding of
  // the stored value can differ. The libraries may accumulate in T.
  float atol = 1e-3f, rtol = 1e-3f;
  if constexpr (std::is_same_v<T, float>) {
    atol = 1e-3f;
    rtol = 1e-3f;
  } else if constexpr (std::is_same_v<T, __half>) {
    if (library) { atol = 5e-2f; rtol = 1e-2f; }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    rtol = 8e-3f; // one unit in the last place
    if (library) { atol = 1e-1f; rtol = 2e-2f; }
  }

  bool ok = true;
  for (size_t i = 0; i < Y_size; i++) {
    float y = static_cast<float>(Y[i]);
    float y_ref = static_cast<float>(Y_ref[i]);
    if (!std::isfinite(y) || !std::isfinite(y_ref) ||
        std::fabs(y - y_ref) > atol + rtol * std::fabs(y_ref)) {
      printf("%f (device) != %f (reference)\n", y, y_ref);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

template<typename T>
__global__
void conv3d_s1(const T * __restrict__ X,
               const T * __restrict__ W,
                     T * __restrict__ Y,
               const int C,
               const int M,
               const int K,
               const int Hin,
               const int Win,
               const int Hout,
               const int Wout,
               const int W_grid)
{
  int n = blockIdx.x;
  int m = blockIdx.y;
  int h = blockIdx.z / W_grid * TILE_WIDTH + threadIdx.y;
  int w = blockIdx.z % W_grid * TILE_WIDTH + threadIdx.x;
  if (h < Hout && w < Wout) {
    float s = 0.0f;
    for (int c = 0; c < C; c++) {
      for (int p = 0; p < K; p++) {
        for (int q = 0; q < K; q++) {
          s += static_cast<float>(X[II(n, c, h+p, w+q)]) *
               static_cast<float>(W[WI(m, c, p, q)]);
        }
      }
    }
    Y[OI(n, m, h, w)] = static_cast<T>(s);
  }
}

template<typename T>
__global__
void conv3d_s2(const T * __restrict__ X,
               const T * __restrict__ W,
                     T * __restrict__ Y,
               const int C,
               const int M,
               const int K,
               const int Hin,
               const int Win,
               const int Hout,
               const int Wout,
               const int W_grid)
{
  int m = blockIdx.x;
  int h = blockIdx.y / W_grid * TILE_WIDTH + threadIdx.y;
  int w = blockIdx.y % W_grid * TILE_WIDTH + threadIdx.x;
  int n = blockIdx.z;
  if (h < Hout && w < Wout) {
    float s = 0.0f;
    for (int c = 0; c < C; c++) {
      for (int p = 0; p < K; p++) {
        for (int q = 0; q < K; q++) {
          s += static_cast<float>(X[II(n, c, h+p, w+q)]) *
               static_cast<float>(W[WI(m, c, p, q)]);
        }
      }
    }
    Y[OI(n, m, h, w)] = static_cast<T>(s);
  }
}

template<typename T>
__global__
void conv3d_s3(const T * __restrict__ X,
               const T * __restrict__ W,
                     T * __restrict__ Y,
               const int C,
               const int M,
               const int K,
               const int Hin,
               const int Win,
               const int Hout,
               const int Wout,
               const int W_grid)
{
  int h = blockIdx.x / W_grid * TILE_WIDTH + threadIdx.y;
  int w = blockIdx.x % W_grid * TILE_WIDTH + threadIdx.x;
  int n = blockIdx.y;
  int m = blockIdx.z;
  if (h < Hout && w < Wout) {
    float s = 0.0f;
    for (int c = 0; c < C; c++) {
      for (int p = 0; p < K; p++) {
        for (int q = 0; q < K; q++) {
          s += static_cast<float>(X[II(n, c, h+p, w+q)]) *
               static_cast<float>(W[WI(m, c, p, q)]);
        }
      }
    }
    Y[OI(n, m, h, w)] = static_cast<T>(s);
  }
}


// Hin = Hout-1+K; max(h+p) is Hin - 1 as max(h) = Hout-1 and max(p) = K-1
template <typename T>
void reference(const T * __restrict__ X,
               const T * __restrict__ W,
                     T * __restrict__ Y,
               const int N,
               const int M,
               const int C,
               const int K,
               const int Hin,
               const int Win,
               const int Hout,
               const int Wout)
{
  for(int n = 0; n < N; n++)
    for(int m = 0; m < M; m++)
      for(int h = 0; h < Hout; h++)
        for(int w = 0; w < Wout; w++) {
          float s = 0.0f;
          for(int c = 0; c < C; c++)
            for(int p = 0; p < K; p++)
              for(int q = 0; q < K; q++)
                s += static_cast<float>(X[II(n, c, h+p, w+q)]) *
                     static_cast<float>(W[WI(m, c, p, q)]);
          Y[OI(n, m, h, w)] = static_cast<T>(s);
        }
}

template <typename T>
bool conv3D(const int N, const int C, const int M, const int Win, const int Hin, const int K, const int repeat)
{
  const int Hout = Hin-K+1;
  const int Wout = Win-K+1;

  size_t X_size = (size_t)N * C * Hin * Win;
  size_t W_size = (size_t)M * C * K * K;
  size_t Y_size = (size_t)N * M * Hout * Wout;
  size_t X_bytes = X_size * sizeof(T);
  size_t W_bytes = W_size * sizeof(T);
  size_t Y_bytes = Y_size * sizeof(T);

  T *X, *W, *Y, *Y_ref;
  X = (T *)malloc(X_bytes); // input
  W = (T *)malloc(W_bytes); // filter
  Y = (T *)malloc(Y_bytes); // output
  Y_ref = (T *)malloc(Y_bytes);

  srand(123);

  // Small zero-mean exact binary fractions keep inputs, outputs, and
  // intermediate Winograd/FP16-accumulated tiles well within FP16 range.
  for (size_t i = 0; i < W_size; i++) W[i] = static_cast<T>((rand() % 31 - 15) / 32.0f);
  for (size_t i = 0; i < X_size; i++) X[i] = static_cast<T>((rand() % 13 - 6) / 16.0f);

  // Fill outputs with quiet NaN (all-ones bytes for FP32/FP16/BF16) so
  // unwritten elements cannot pass verification.
  std::memset(static_cast<void*>(Y), 0xFF, Y_bytes);
  std::memset(static_cast<void*>(Y_ref), 0xFF, Y_bytes);

  reference(X, W, Y_ref, N, M, C, K, Hin, Win, Hout, Wout);

  T *dX, *dW, *dY;
  checkCUDA(cudaMalloc((void **)&dX, X_bytes));
  checkCUDA(cudaMalloc((void **)&dW, W_bytes));
  checkCUDA(cudaMalloc((void **)&dY, Y_bytes));

  checkCUDA(cudaMemcpy(dX, X, X_bytes, cudaMemcpyHostToDevice));
  checkCUDA(cudaMemcpy(dW, W, W_bytes, cudaMemcpyHostToDevice));
  checkCUDA(cudaMemcpy(dY, Y, Y_bytes, cudaMemcpyHostToDevice));

  int W_grid = (Wout + TILE_WIDTH - 1) / TILE_WIDTH;
  int H_grid = (Hout + TILE_WIDTH - 1) / TILE_WIDTH;
  int Z = H_grid * W_grid;

  printf("input dimensions: C=%d Win=%d Hin=%d\n", C, Win, Hin);
  printf("output dimensions: M=%d Wout=%d Hout=%d\n", M, Wout, Hout);
  printf("3D grid dimensions: N=%d M=%d Z=%d\n", N, M, Z);

  // try grid organizations
  dim3 grids_s1 (N, M, Z);
  dim3 grids_s2 (M, Z, N);
  dim3 grids_s3 (Z, N, M);
  dim3 blocks (TILE_WIDTH, TILE_WIDTH, 1);

  bool ok = true;

  checkCUDA(cudaDeviceSynchronize());

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    conv3d_s1 <<< grids_s1, blocks >>> (dX, dW, dY, C, M, K, Hin, Win, Hout, Wout, W_grid);
  }

  checkCUDA(cudaDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time of conv3d_s1 kernel: %f (us)\n",
         (time * 1e-3f) / repeat);
  checkCUDA(cudaMemcpy(Y, dY, Y_bytes, cudaMemcpyDeviceToHost));
  ok &= verify(Y, Y_ref, Y_size);

  checkCUDA(cudaMemset(dY, 0xFF, Y_bytes));
  checkCUDA(cudaDeviceSynchronize());
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    conv3d_s2 <<< grids_s2, blocks >>> (dX, dW, dY, C, M, K, Hin, Win, Hout, Wout, W_grid);
  }

  checkCUDA(cudaDeviceSynchronize());
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time of conv3d_s2 kernel: %f (us)\n",
         (time * 1e-3f) / repeat);
  checkCUDA(cudaMemcpy(Y, dY, Y_bytes, cudaMemcpyDeviceToHost));
  ok &= verify(Y, Y_ref, Y_size);

  checkCUDA(cudaMemset(dY, 0xFF, Y_bytes));
  checkCUDA(cudaDeviceSynchronize());
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    conv3d_s3 <<< grids_s3, blocks >>> (dX, dW, dY, C, M, K, Hin, Win, Hout, Wout, W_grid);
  }

  checkCUDA(cudaDeviceSynchronize());
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time of conv3d_s3 kernel: %f (us)\n",
         (time * 1e-3f) / repeat);
  checkCUDA(cudaMemcpy(Y, dY, Y_bytes, cudaMemcpyDeviceToHost));
  ok &= verify(Y, Y_ref, Y_size);

#ifdef CUDNN_CONV
  checkCUDA(cudaMemset(dY, 0xFF, Y_bytes));
  checkCUDA(cudaDeviceSynchronize());
  bool s4_ok = false;
  #include "conv3d_s4.cu"
  if (s4_ok) {
    checkCUDA(cudaMemcpy(Y, dY, Y_bytes, cudaMemcpyDeviceToHost));
    ok &= verify(Y, Y_ref, Y_size, true);
  } else {
    printf("FAIL\n");
    ok = false;
  }
#endif

  free(X);
  free(W);
  free(Y);
  free(Y_ref);
  checkCUDA(cudaFree(dX));
  checkCUDA(cudaFree(dW));
  checkCUDA(cudaFree(dY));
  return ok;
}

int main(int argc, char* argv[]) {
  if (argc != 8) {
    printf("Usage: %s <batch size:N> <input channels:C> <output feature maps:M>", argv[0]);
    printf(" <input width:Win> <input height:Hin> <kernel size:K> <repeat>\n");
    return 1;
  }

  int N = atoi(argv[1]);
  int C = atoi(argv[2]);
  int M = atoi(argv[3]);
  int W = atoi(argv[4]);
  int H = atoi(argv[5]);
  int K = atoi(argv[6]);
  int repeat = atoi(argv[7]);

  bool ok = true;

  printf("\n========== Warmup start ==========\n");
  ok &= conv3D<float>(N, C, M, W, H, K, 1000);
  printf("\n========== Warmup done ==========\n");

  printf("\n3D convolution (FP32)\n");
  ok &= conv3D<float>(N, C, M, W, H, K, repeat);

  printf("\n3D convolution (FP16)\n");
  ok &= conv3D<__half>(N, C, M, W, H, K, repeat);

  printf("\n3D convolution (BF16)\n");
  ok &= conv3D<__nv_bfloat16>(N, C, M, W, H, K, repeat);

  return ok ? 0 : 1;
}
